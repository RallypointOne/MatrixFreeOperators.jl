#--------------------------------------------------------------------------------# Conservative, slope-limited coarse–fine ghost fill

"""
    ConservativeLimited()

Ghost-fill policy for conserved hyperbolic state on a refined [`BlockForest`](@ref),
selected per call: `halo_update!(x, g, ConservativeLimited())`.

The default [`halo_update!`](@ref) fill is built for elliptic and diffusive stencils:
quadratic, unlimited, one ghost layer, and flux-matched to the Laplacian. A shock
needs the opposite trade-off — no new extrema (an overshoot in density or a mass
fraction is a negative pressure a step later), as many ghost layers as the
reconstruction stencil reads, and ghost values that are honest cell averages. This
policy gives that:

- **same-level faces**: plain copies of all `halo` layers (the default schedule's
  copies, which are width-generic);
- **fine → coarse**: each coarse ghost cell is the `2⁻ᴺ` volume average of the fine
  interior cells it covers, so the coarse leaf sees the fine data as the coarse
  cell averages they are;
- **coarse → fine**: each fine ghost cell is the coarse cell value plus minmod-limited
  slopes times the sub-cell offset (`±1/4` coarse cell per dimension), limited
  componentwise for `SVector` state. The limiter makes the fill monotone: a fine
  ghost never leaves the range of the coarse cell and its neighbors. Slopes use the
  coarse leaf's interior plus the coarse ghosts the fine → coarse phase has just
  written; a tangential slope that would need a coarse cell outside the coarse
  leaf's interior is taken as zero (first order at the coarse leaf's tangential
  edges), which keeps the fill independent of phase order and of the physical-BC
  pass.

Phases run copies → averages → prolongation; prolongation reads the averaged
coarse ghosts, nothing else crosses phases.

**Corner ghosts are not filled** across coarse–fine faces (same-level copies span the
full transverse extent and carry whatever the neighbor's ghosts held). A
dimension-by-dimension finite-volume sweep reads only face-normal ghosts, so this is
enough for MUSCL/WENO-type schemes; an unsplit corner-transport scheme is not
supported.

Requirements on a refined forest: every `blocksize` even, `≥ 4`, and `≥ 2·halo`
(a coarse ghost layer averages two fine interior layers). Host loops with scalar
indexing: CPU storage only (vector-of-blocks or a packed field on the CPU). Not
linear — there is no adjoint and no AD rule; use it for explicit time stepping.

See also: [`halo_update!`](@ref), [`FluxRegister`](@ref).
"""
struct ConservativeLimited end

function _validate_conservative(bf::BlockForest{N}) where {N}
    ok = all(d -> iseven(bf.blocksize[d]) && bf.blocksize[d] ≥ max(4, 2 * bf.halo[d]), 1:N)
    ok || throw(
        ArgumentError(
            "the conservative coarse–fine fill requires an even blocksize ≥ max(4, " *
            "2·halo) in every dimension, got blocksize $(bf.blocksize) with halo $(bf.halo)",
        ),
    )
    return nothing
end

# One record per (coarse face × abutting fine leaf). Walked from the coarse side,
# like `_emit_restrict!`, so the fine children of each coarse face appear once.
function _build_conservative_schedule(bf::BlockForest{N}) where {N}
    forest = bf.forest
    forest.uniform[] || _validate_conservative(bf)
    faces = _CFFace{N}[]
    for (i, K) ∈ enumerate(forest.leaves), d ∈ 1:N, side ∈ (-1, 1)
        nbr = face_neighbor(forest, K, d, side)
        (nbr === nothing || is_leaf(forest, nbr)) && continue
        leaf_covering(forest, nbr) === nothing || continue      # K is the finer side
        facing = side == 1 ? 0 : 1
        for child ∈ children(nbr)
            (child.coords[d] & 1) == facing || continue
            is_leaf(forest, child) || _throw_unbalanced(K)
            push!(faces, _CFFace{N}(i, leaf_index(forest, child), d, side, child.coords .& 1))
        end
    end
    return ConservativeSchedule{N}(faces, forest.generation[])
end

function _conservative_schedule(bf::BlockForest)
    sched = bf.schedule_cons[]
    sched.generation == bf.forest.generation[] && return sched
    sched = _build_conservative_schedule(bf)
    bf.schedule_cons[] = sched
    return sched
end

"""
    halo_update!(x::AbstractBlockField, g::BlockForest, ::ConservativeLimited) -> x

Fill every leaf's inter-block ghosts — all `halo` layers — with the conservative,
slope-limited coarse–fine fill described under [`ConservativeLimited`](@ref).
Physical domain faces are still the job of [`apply_bc!`](@ref), run afterwards.
"""
function halo_update!(x::AbstractBlockField, g::BlockForest, ::ConservativeLimited)
    _require_current(x)
    sched = _exchange_schedule(g)
    cons = _conservative_schedule(g)
    store, lay = _storage(x), _layout(x)
    _run_copies!(store, lay, sched.copies)
    foreach(f -> _cf_average!(store, lay, f, g.halo, g.blocksize), cons.faces)
    T = eltype(g.spacing0)
    foreach(f -> _cf_prolong!(store, lay, f, g.halo, g.blocksize, T), cons.faces)
    return x
end

# Coarse ghost slab of a C/F face (all h layers, the fine leaf's half of the
# tangential interior), in the coarse leaf's padded indices.
function _cf_coarse_ghost_box(f::_CFFace{N}, h::NTuple{N,Int}, n::NTuple{N,Int}) where {N}
    return ntuple(Val(N)) do t
        if t == f.d
            f.side == -1 ? (1:h[t]) : ((h[t] + n[t] + 1):(2h[t] + n[t]))
        else
            half = n[t] >> 1
            lo = h[t] + f.quadrant[t] * half + 1
            lo:(lo + half - 1)
        end
    end
end

# Fine ghost slab of a C/F face (all h layers, the fine leaf's full tangential
# interior), in the fine leaf's padded indices. The fine leaf sees the face on
# side -f.side.
function _cf_fine_ghost_box(f::_CFFace{N}, h::NTuple{N,Int}, n::NTuple{N,Int}) where {N}
    return ntuple(Val(N)) do t
        if t == f.d
            f.side == 1 ? (1:h[t]) : ((h[t] + n[t] + 1):(2h[t] + n[t]))
        else
            (h[t] + 1):(h[t] + n[t])
        end
    end
end

# Lowest-corner fine interior cell under coarse ghost cell I: coarse ghost layer j
# (counted out from the face) covers fine interior layers 2j-1 and 2j.
@inline function _cf_fine_base(
    f::_CFFace{N}, I::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}
) where {N}
    return CartesianIndex(
        ntuple(Val(N)) do t
            if t == f.d
                if f.side == -1                    # fine leaf below: its high face
                    j = h[t] + 1 - I[t]
                    h[t] + n[t] + 1 - 2j
                else                               # fine leaf above: its low face
                    j = I[t] - h[t] - n[t]
                    h[t] + 2j - 1
                end
            else
                a = I[t] - h[t] - f.quadrant[t] * (n[t] >> 1)
                h[t] + 2a - 1
            end
        end,
    )
end

function _cf_average!(store, lay::BlockLayout, f::_CFFace{N}, h, n) where {N}
    C = _leaf_array(store, lay, f.coarse)
    F = _leaf_array(store, lay, f.fine)
    cube = CartesianIndices(ntuple(_ -> 0:1, Val(N)))
    @inbounds for I ∈ CartesianIndices(_cf_coarse_ghost_box(f, h, n))
        base = _cf_fine_base(f, I, h, n)
        s = zero(eltype(C))
        for o ∈ cube
            s += F[base + o]
        end
        C[I] = s / (1 << N)
    end
    return nothing
end

@inline _minmod(a::Number, b::Number) = ifelse(a * b > 0, ifelse(abs(a) < abs(b), a, b), zero(a))
@inline _minmod_slope(um, u0, up) = _minmod.(up - u0, u0 - um)

# Coarse cell containing fine ghost cell I, and the fine cell's offset from that
# coarse cell's center in coarse-cell units (±1/4 per dimension).
@inline function _cf_coarse_cell(
    f::_CFFace{N}, I::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}, ::Type{T}
) where {N,T}
    q = T(1) / 4
    idx = ntuple(Val(N)) do t
        if t == f.d
            k = f.side == 1 ? h[t] + 1 - I[t] : I[t] - h[t] - n[t]   # fine layer from the face
            c = (k + 1) >> 1                                         # coarse layer from the face
            f.side == 1 ? h[t] + n[t] + 1 - c : h[t] + c
        else
            b = I[t] - h[t]
            h[t] + f.quadrant[t] * (n[t] >> 1) + ((b + 1) >> 1)
        end
    end
    ξ = ntuple(Val(N)) do t
        if t == f.d
            k = f.side == 1 ? h[t] + 1 - I[t] : I[t] - h[t] - n[t]
            # coarse above the fine leaf (side -1): the odd layer is the lower half
            (isodd(k) == (f.side == -1)) ? -q : q
        else
            isodd(I[t] - h[t]) ? -q : q
        end
    end
    return CartesianIndex(idx), ξ
end

function _cf_prolong!(store, lay::BlockLayout, f::_CFFace{N}, h, n, ::Type{T}) where {N,T}
    C = _leaf_array(store, lay, f.coarse)
    F = _leaf_array(store, lay, f.fine)
    @inbounds for I ∈ CartesianIndices(_cf_fine_ghost_box(f, h, n))
        (Ic, ξ) = _cf_coarse_cell(f, I, h, n, T)
        u0 = C[Ic]
        v = u0
        for t ∈ 1:N
            e = CartesianIndex(ntuple(s -> s == t ? 1 : 0, Val(N)))
            # Normal: one neighbor is the coarse ghost the averages just wrote.
            # Tangential: interior neighbors only, else zero slope.
            t == f.d || (h[t] + 1 ≤ Ic[t] - 1 && Ic[t] + 1 ≤ h[t] + n[t]) || continue
            v = v + ξ[t] * _minmod_slope(C[Ic - e], u0, C[Ic + e])
        end
        F[I] = v
    end
    return nothing
end
