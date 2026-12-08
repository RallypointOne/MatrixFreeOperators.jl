#--------------------------------------------------------------------------------# Conservative, slope-limited coarse–fine ghost fill
#
# Reading order: the policy and its three-phase `halo_update!`, the two coarse–fine
# phases, the index geometry both phases share, then the face list they walk.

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

See also: [`halo_update!`](@ref).
"""
struct ConservativeLimited end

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
    T = eltype(g.spacing0)
    # 1. Same-level faces: copy the neighbor's interior layers.
    _run_copies!(store, lay, sched.copies)
    # 2. Fine → coarse: average. Runs first because phase 3 reads what it writes.
    foreach(f -> _cf_average!(store, lay, f, g.halo, g.blocksize), cons.faces)
    # 3. Coarse → fine: parent value plus limited slopes.
    foreach(f -> _cf_prolong!(store, lay, f, g.halo, g.blocksize, T), cons.faces)
    return x
end

#--------------------------------------------------------------------------------# Phase 2: fine → coarse

# Each coarse ghost cell becomes the mean of the 2ᴺ fine interior cells it covers.
function _cf_average!(store, lay::BlockLayout, f::_CFFace{N}, h, n) where {N}
    C = _leaf_array(store, lay, f.coarse)
    F = _leaf_array(store, lay, f.fine)
    @inbounds for I ∈ _cf_coarse_ghosts(f, h, n)
        s = zero(eltype(C))
        for J ∈ _cf_children(f, I, h, n)
            s += F[J]
        end
        C[I] = s / (1 << N)
    end
    return nothing
end

#--------------------------------------------------------------------------------# Phase 3: coarse → fine

# Each fine ghost cell becomes its coarse parent's value plus, per dimension, a
# quarter-cell step along the parent's limited slope — the same reconstruction
# regridding uses (`_transfer_ccl_at`), with the same slope seam. The ±1/4 steps of
# a parent's 2ᴺ children cancel, so the children average back to the parent.
function _cf_prolong!(store, lay::BlockLayout, f::_CFFace{N}, h, n, ::Type{T}) where {N,T}
    C = _leaf_array(store, lay, f.coarse)
    F = _leaf_array(store, lay, f.fine)
    @inbounds for I ∈ _cf_fine_ghosts(f, h, n)
        P = _cf_parent(f, I, h, n)
        ξ = _cf_offset(f, I, h, n, T)
        u = C[P]
        v = u
        for t ∈ 1:N
            _cf_has_slope(f, P, t, h, n) || continue
            e = _unitindex(Val(N), t)
            v += ξ[t] * _interior_slope(SlopeLimited(), C[P - e], u, C[P + e])
        end
        F[I] = v
    end
    return nothing
end

# A slope needs both of the parent's neighbors along dimension `t` to hold valid
# data. Along the face normal they always do: one is interior, the other is a
# coarse ghost that phase 2 has just averaged. Along the face, a neighbor outside
# the coarse leaf's interior may not be filled yet (it belongs to the BC pass or to
# another face), so a parent on a tangential edge gets no slope — first order there,
# and the fill never depends on what ran before it.
@inline _cf_has_slope(f::_CFFace, P, t, h, n) =
    t == f.d || (h[t] + 1 < P[t] < h[t] + n[t])

#--------------------------------------------------------------------------------# Geometry of one coarse–fine face
#
# Every function below answers "which array index is that cell?", one dimension at
# a time. Three things are kept apart so each is written exactly once:
#
#   1. Padding.  A leaf's array holds h ghost layers, n interior cells, h ghost
#      layers: interior position a is index h + a.
#   2. The face. Along the face normal, layers are counted outward from the face —
#      layer 1 touches it — so a low face and a high face share one formula.
#   3. The 2:1 map. With cells numbered 1, 2, 3, … from a shared origin, coarse
#      cell j is fine cells 2j-1 and 2j; fine cell k lies in coarse cell ⌈k/2⌉, in
#      the half nearer the origin when k is odd.
#
# Across the face (h = 2; dotted cells are ghosts, numbers are layers):
#
#     coarse   ┄┄┬───────┬───────┼┄┄┄┄┄┄┄┬┄┄┄┄┄┄┄┐
#     leaf       │   2   │   1   │   1   ┆   2   ┆   coarse ghosts: phase 2 writes
#              ┄┄┴───────┴───────┼┄┄┄┄┄┄┄┴┄┄┄┄┄┄┄┘
#     fine               ┌┄┄┄┬┄┄┄┼───┬───┬───┬───┬┄┄
#     leaf               ┆ 2 ┆ 1 │ 1 │ 2 │ 3 │ 4 │   fine ghosts: phase 3 writes
#                        └┄┄┄┴┄┄┄┼───┴───┴───┴───┴┄┄
#                                ↑ face
#
# Coarse ghost layer 1 lies over fine interior layers 1 and 2, layer 2 over 3 and 4.
# Fine ghost layers 1 and 2 both lie in coarse interior layer 1; layer 1 is the half
# nearer the face. With n = 8 and the face on the coarse leaf's high side, that is
# coarse ghost index 11 ← fine indices 3:4, and fine ghost indices 2, 1 ← coarse
# index 10.
#
# Along the face the shared origin is the low end of the fine leaf, which starts
# `_cf_shift` coarse cells into the coarse leaf (0, or half of it):
#
#     coarse leaf   │   1   │   2   │   3   │   4   │   5   │   6   │   7   │   8   │
#     fine leaf, quadrant 1 (shift 4)               │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │
#
# `f.side` is the side of the **coarse** leaf the face is on (-1 low, +1 high); the
# fine leaf sees the same face on side `-f.side`.

# -- 1 and 2: layer k, counted outward from the face on `side`, as a padded index.
@inline _ghost_layers(side, h, n) = side == -1 ? (1:h) : ((h + n + 1):(2h + n))
@inline _interior_layer(side, k, h, n) = side == -1 ? h + k : h + n + 1 - k
# ... and back: which ghost layer padded index i is.
@inline _which_ghost_layer(side, i, h, n) = side == -1 ? h + 1 - i : i - h - n

# -- 3: the 2:1 map.
@inline _fine_pair(j) = (2j - 1, 2j)
@inline _coarse_of(k) = (k + 1) >> 1
@inline _near_half(k) = isodd(k)

# Coarse cells along tangential dimension t that lie before the fine leaf's half.
@inline _cf_shift(f::_CFFace, t, n) = f.quadrant[t] * (n[t] >> 1)

# The coarse leaf's ghost cells on this face: every ghost layer, across the fine
# leaf's half of the coarse leaf's tangential interior.
function _cf_coarse_ghosts(f::_CFFace{N}, h::NTuple{N,Int}, n::NTuple{N,Int}) where {N}
    return CartesianIndices(
        ntuple(Val(N)) do t
            if t == f.d
                _ghost_layers(f.side, h[t], n[t])
            else
                first_cell = h[t] + _cf_shift(f, t, n) + 1
                first_cell:(first_cell + (n[t] >> 1) - 1)
            end
        end,
    )
end

# The fine leaf's ghost cells on this face: every ghost layer, across its whole
# tangential interior.
function _cf_fine_ghosts(f::_CFFace{N}, h::NTuple{N,Int}, n::NTuple{N,Int}) where {N}
    return CartesianIndices(
        ntuple(Val(N)) do t
            t == f.d ? _ghost_layers(-f.side, h[t], n[t]) : ((h[t] + 1):(h[t] + n[t]))
        end,
    )
end

# The 2ᴺ fine interior cells under coarse ghost cell I. The fine leaf's layers run
# toward lower indices on its high face, hence the min/max.
@inline function _cf_children(
    f::_CFFace{N}, I::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}
) where {N}
    return CartesianIndices(
        ntuple(Val(N)) do t
            (a, b) = if t == f.d
                j = _which_ghost_layer(f.side, I[t], h[t], n[t])
                _interior_layer.(-f.side, _fine_pair(j), h[t], n[t])
            else
                h[t] .+ _fine_pair(I[t] - h[t] - _cf_shift(f, t, n))
            end
            min(a, b):max(a, b)
        end,
    )
end

# The coarse interior cell that contains fine ghost cell I.
@inline function _cf_parent(
    f::_CFFace{N}, I::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}
) where {N}
    return CartesianIndex(
        ntuple(Val(N)) do t
            if t == f.d
                k = _which_ghost_layer(-f.side, I[t], h[t], n[t])
                _interior_layer(f.side, _coarse_of(k), h[t], n[t])
            else
                h[t] + _cf_shift(f, t, n) + _coarse_of(I[t] - h[t])
            end
        end,
    )
end

# Where fine ghost cell I sits inside its parent, measured from the parent's center
# in coarse-cell units: ±1/4 per dimension. The near half is toward the face along
# the normal (direction `f.side` as the coarse leaf sees it) and toward lower
# indices along the face.
@inline function _cf_offset(
    f::_CFFace{N}, I::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}, ::Type{T}
) where {N,T}
    q = T(1) / 4
    return ntuple(Val(N)) do t
        if t == f.d
            k = _which_ghost_layer(-f.side, I[t], h[t], n[t])
            _near_half(k) ? f.side * q : -f.side * q
        else
            _near_half(I[t] - h[t]) ? -q : q
        end
    end
end

#--------------------------------------------------------------------------------# Face list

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
