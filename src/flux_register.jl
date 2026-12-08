#--------------------------------------------------------------------------------# Flux register (refluxing at coarse–fine faces)

"""
    FluxRegister(bf::BlockForest, ::Type{E})
    FluxRegister(u::AbstractBlockField)

Coarse–fine flux register for a conservative finite-volume update on a refined
[`BlockForest`](@ref), with face fluxes of element type `E` (a scalar or an
`SVector` of conserved components; the field's eltype for the second form).

**Why it is needed.** A finite-volume update is conservative because each face flux
leaves one cell and enters its neighbor. At a 2:1 face that breaks: the coarse leaf
computes one flux through its face from its own reconstruction, the fine leaves
compute `2^(N-1)` fluxes through the same area from theirs, and the two disagree.
The fine side is the better estimate, so refluxing replaces the coarse flux by the
area average of the fine ones in the coarse cells next to the face — after which the
total over the forest changes only through the physical boundary, to round-off.

**Use.** In the per-leaf sweep, after computing the fluxes through a leaf's boundary
faces, deposit them with [`store_flux!`](@ref) (a no-op for faces that are not
coarse–fine); after the time step's last stage call [`reflux!`](@ref), which applies
the correction and clears the register. Multi-stage schemes deposit every stage with
its weight in the final update (`1/2` and `1/2` for SSP-RK2, `1/6, 1/6, 2/3` for
SSP-RK3), so the register holds the effective flux of the whole step.

Global time step only (no subcycling). Built for the forest generation it was
constructed on — allocate a new register after a regrid; a stale one throws. Host
storage. Each (leaf, face) owns its own buffer, so per-leaf threaded sweeps can
deposit concurrently.

See also: [`ConservativeLimited`](@ref), [`halo_update!`](@ref).
"""
struct FluxRegister{N,E,A<:AbstractArray{E,N},G<:BlockForest{N}}
    grid::G
    faces::Vector{_CFFace{N}}
    slot::Array{Int,3}          # (leaf, dim, 1 = low / 2 = high) → buffer index, 0 = not C/F
    buffers::Vector{A}          # one per C/F leaf face, the face's shape (size 1 along dim)
    generation::Int
end

function FluxRegister(bf::BlockForest{N}, ::Type{E}) where {N,E}
    sched = _conservative_schedule(bf)
    n = bf.blocksize
    slot = zeros(Int, nleaves(bf), N, 2)
    buffers = Array{E,N}[]
    function claim!(i, d, side)
        s = _side_slot(side)
        slot[i, d, s] == 0 || return nothing
        push!(buffers, zeros(E, ntuple(t -> t == d ? 1 : n[t], Val(N))))
        slot[i, d, s] = length(buffers)
        return nothing
    end
    foreach(sched.faces) do f
        claim!(f.coarse, f.d, f.side)
        claim!(f.fine, f.d, -f.side)
    end
    return FluxRegister{N,E,Array{E,N},typeof(bf)}(bf, sched.faces, slot, buffers, sched.generation)
end
FluxRegister(u::AbstractBlockField) = FluxRegister(u.grid, eltype(u))

function _require_current(reg::FluxRegister)
    reg.generation == reg.grid.forest.generation[] || throw(
        ArgumentError(
            "this FluxRegister was built before the forest was regridded; build a new " *
            "one on the current forest",
        ),
    )
    return nothing
end

"""
    store_flux!(reg::FluxRegister, i, d, side, F; weight=1) -> reg

Deposit `weight .* F` for the boundary face of leaf `i` normal to dimension `d` on
`side` (`-1` low, `+1` high). `F` holds the physical flux in the `+e_d` direction at
each face cell — exactly the values the leaf's update used — shaped like the face:
the leaf's `blocksize` with extent 1 along `d` (e.g. `view(Fx, 1:1, :)` for the low
x-face of a `(n₁+1) × n₂` x-flux array). Accumulates across calls, so each stage of
a multi-stage scheme deposits with its weight. Returns immediately for a face that is
not a coarse–fine face, so a sweep can call it on every boundary face unconditionally.
"""
function store_flux!(reg::FluxRegister, i::Integer, d::Integer, side::Integer, F; weight=1)
    _require_current(reg)
    k = reg.slot[i, d, _side_slot(side)]
    k == 0 && return reg
    buf = reg.buffers[k]
    size(F) == size(buf) || throw(
        DimensionMismatch("face flux has size $(size(F)), the register face expects $(size(buf))"),
    )
    buf .+= weight .* F
    return reg
end

"""
    reflux!(u::AbstractBlockField, reg::FluxRegister, dt) -> u

Correct the coarse cells next to every coarse–fine face for the flux mismatch the
step accumulated in `reg`: with `F_C` the deposited coarse flux and `F̄_f` the area
average of the deposited fine fluxes over the same face cell,
`u_C += side · dt/Δx_C · (F_C − F̄_f)` (`side` the coarse leaf's face side). Then
zero the register for the next step. Interior cells only; refill ghosts afterwards.
"""
function reflux!(u::AbstractBlockField, reg::FluxRegister{N}, dt) where {N}
    _require_current(u)
    _require_current(reg)
    u.grid === reg.grid || throw(ArgumentError("field and FluxRegister are on different forests"))
    bf = reg.grid
    (h, n) = (bf.halo, bf.blocksize)
    for f ∈ reg.faces
        C = _block_array(u, f.coarse)
        FC = reg.buffers[reg.slot[f.coarse, f.d, _side_slot(f.side)]]
        Ff = reg.buffers[reg.slot[f.fine, f.d, _side_slot(-f.side)]]   # the fine leaf sees -side
        Δ = _leaf_spacing(bf, bf.forest.leaves[f.coarse].level)[f.d]
        w = f.side * dt / Δ
        @inbounds for J ∈ _cf_face_cells(f, n)
            s = zero(eltype(Ff))
            for K ∈ _cf_fine_faces(f, J, n)
                s += Ff[K]
            end
            Fbar = s / (1 << (N - 1))
            C[_cf_coarse_cell(f, J, h, n)] += w * (FC[J] - Fbar)
        end
    end
    foreach(b -> fill!(b, zero(eltype(b))), reg.buffers)
    return u
end

#--------------------------------------------------------------------------------# Face geometry
# A register buffer is indexed like its face: 1 along the normal `f.d`, the leaf's
# interior numbering 1:n along the face. A fine leaf covers half of the coarse face,
# starting `_cf_shift` coarse cells in (diagram in conservative_fill.jl):
#
#     coarse face   │   1   │   2   │   3   │   4   │   5   │   6   │   7   │   8   │
#     fine face, quadrant 1 (shift 4)               │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │
#
# With n = 8 and quadrant 1, coarse face cell 6 lies over fine face cells 3:4.

# Third index of `reg.slot` for a leaf's low / high face.
@inline _side_slot(side) = side == -1 ? 1 : 2

# The coarse face cells the fine leaf of `f` covers, in the coarse buffer's indexing.
function _cf_face_cells(f::_CFFace{N}, n::NTuple{N,Int}) where {N}
    return CartesianIndices(
        ntuple(Val(N)) do t
            if t == f.d
                1:1
            else
                first_cell = _cf_shift(f, t, n) + 1
                first_cell:(first_cell + (n[t] >> 1) - 1)
            end
        end,
    )
end

# The 2ᴺ⁻¹ fine face cells over coarse face cell J, in the fine buffer's indexing.
@inline function _cf_fine_faces(
    f::_CFFace{N}, J::CartesianIndex{N}, n::NTuple{N,Int}
) where {N}
    return CartesianIndices(
        ntuple(Val(N)) do t
            if t == f.d
                1:1
            else
                (a, b) = _fine_pair(J[t] - _cf_shift(f, t, n))
                a:b
            end
        end,
    )
end

# The coarse leaf's interior cell behind coarse face cell J, in padded indexing.
@inline function _cf_coarse_cell(
    f::_CFFace{N}, J::CartesianIndex{N}, h::NTuple{N,Int}, n::NTuple{N,Int}
) where {N}
    return CartesianIndex(
        ntuple(t -> t == f.d ? _interior_layer(f.side, 1, h[t], n[t]) : h[t] + J[t], Val(N))
    )
end
