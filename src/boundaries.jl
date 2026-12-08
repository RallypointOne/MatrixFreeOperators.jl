#--------------------------------------------------------------------------------# Boundary conditions
#
# Reading order: the boundary-condition types; what each one declares; the face
# geometry every ghost sweep shares; the ghost fill, with its mirror and callback
# halves; the adjoint fold; ghost zeroing; the inhomogeneous offsets.

"""
    AbstractBC

Supertype for boundary conditions attached to grid faces.

`apply_bc!` enforces only the *homogeneous* part of a boundary condition, so every
linear operator satisfies `L(0) = 0`; inhomogeneous boundary data enters a solve
separately through [`boundary_rhs`](@ref).
"""
abstract type AbstractBC end

"""
    Periodic()

Periodic boundary condition. Must be paired on both faces of a dimension.
"""
struct Periodic <: AbstractBC end

"""
    Dirichlet(value=0)

Dirichlet boundary condition `u = value` at the face. The homogeneous part fills
ghost cells by antisymmetric mirroring (`ghost = -interior`); `value` contributes
only through [`boundary_rhs`](@ref).
"""
struct Dirichlet{T} <: AbstractBC
    value::T
end
Dirichlet() = Dirichlet(0)

"""
    Neumann(flux=0)

Neumann boundary condition `∂u/∂n = flux` at the face (outward normal). The
homogeneous part fills ghost cells by symmetric mirroring (`ghost = interior`);
`flux` contributes only through [`boundary_rhs`](@ref).
"""
struct Neumann{T} <: AbstractBC
    flux::T
end
Neumann() = Neumann(0)

"""
    Interface()

Inter-block interface "boundary" carried on faces whose ghost values are
external inputs: every face of a [`BlockForest`](@ref) leaf grid, and the
partition-cut faces of a [`partition_grid`](@ref) slab. The homogeneous fill
(`apply_bc!`/`fold_bc!`) and the inhomogeneous lift skip `Interface` faces:
those ghosts are filled by [`halo_update!`](@ref) (forest) or a distributed
exchange (slabs), and physical-boundary ghosts by the forest-level face passes,
so per-leaf BC sweeps never touch a ghost slab. Internal (not exported):
`leaf_grid` and `partition_grid` place it — in a user grid's bc it is rejected
at `BlockForest` construction, and hand-placed on a plain `CartesianGrid` it
would leave ghosts silently unfilled.
"""
struct Interface <: AbstractBC end

"""
    FunctionBC(f)

Boundary condition whose ghost fill is the user callback `f`, for physical faces the
homogeneous mirrors cannot express: a reflecting wall (flip only the normal momentum
of an `SVector` state), a state-dependent inflow, an extrapolation outflow. Works as
a face BC on a [`CartesianGrid`](@ref) and on a [`BlockForest`](@ref) (whose
`apply_bc!` face pass calls it on every boundary leaf).

`f(ghost, interior, dim, side)` fills `ghost` in place and is called once per
(face, block), after the faces of dimensions `1:dim-1` are filled:

- `ghost` and `interior` are views of the padded array of the same shape: all `halo`
  ghost layers, and the `halo` interior layers next to the face. Along `dim` both
  are ordered **outward from the face** — index `k` is the `k`-th layer from the
  face on either side, so `ghost[k]` is the mirror image of `interior[k]` on the low
  and the high face alike. Transverse dimensions span the full padded extent (ghost
  layers of lower dimensions included, already filled, so corners come out as
  ghost-of-ghost values like the built-in BCs). Ghost layers of *higher* dimensions
  are in the views too, and where that face is itself a physical boundary they have
  not been filled yet in this pass: their values are arbitrary on input
  (uninitialised on a field's first fill), and whatever `f` writes across them is
  overwritten when that dimension is filled. So `f` must not throw on arbitrary
  values there — guard a `sqrt` or a division.
- `dim` is the face-normal dimension and `side` is `-1` (low) or `+1` (high), so the
  outward normal is `side · e_dim`.

```julia
# reflecting wall for state (ρ, ρu, ρv, ρE) on a y-face: mirror, flip ρv
reflect(u) = SVector(u[1], u[2], -u[3], u[4])
wall = FunctionBC((g, i, d, s) -> (g .= reflect.(i)))
# zeroth-order extrapolation outflow
outflow = FunctionBC((g, i, d, s) -> (g .= selectdim(i, d, 1:1)))
```

Time-dependent data: the callback has no time argument; close over a `Ref` and
update it before each fill (`tnow = Ref(0.0); FunctionBC((g, i, d, s) -> … tnow[] …)`).

The callback is arbitrary code, so the BC is **not linear**, and neither is any
ghost-reading operator on a grid that carries one: `islinear` and `isselfadjoint`
are `false` for the stencil leaves there, so `prepare`, `adjoint` and
`boundary_rhs` throw rather than treat the fill as a linear map (`fold_bc!` throws
too — there is no adjoint to fold). `apply!` still works, which is all explicit
time stepping needs; for a Krylov solve hand over the Jacobian from
[`linearize`](@ref). It runs only on the host loops — a packed field on a GPU
backend throws.
"""
struct FunctionBC{F} <: AbstractBC
    f::F
end

#--------------------------------------------------------------------------------# What each boundary condition declares
#
# A boundary condition is a type plus its answers to the questions below. The first
# three are the tables in this section; the rest are methods on the sweep primitives
# further down, each next to the default it overrides.
#
#   _linear_bc        is its ghost fill a linear map with a declared transpose?
#   _bc_sign          a mirror BC's sign: ghost = sign · source
#   _require_face_bc  may it back a BlockForest's physical boundary?
#   _fill_ghost!      one ghost layer                    (default: the mirror)
#   _fill_face!       a whole face at once               (default: nothing)
#   _fold_ghost!      the transpose of `_fill_ghost!`    (default: the mirror's)
#   _offset_ghost!    its inhomogeneous ghost offset     (no default)
#
# Operators ask three more, each in its own file: `_copy_coeff_ghost!` (diffusion),
# `_diag_face_weight` (diagonal) and `_same_bc_kind` (prolongation).

# Whether a BC's ghost fill is a linear map of the interior with a declared transpose
# (`_fold_ghost!`). Defaults to the weaker claim, like the operator traits: a BC that
# does not opt in makes every ghost-reading operator on its grid nonlinear (see
# `_linear_grid`), so `prepare`, `adjoint` and `boundary_rhs` throw instead of
# treating an arbitrary fill as a linear map.
_linear_bc(::AbstractBC) = false
_linear_bc(::Periodic) = true
_linear_bc(::Dirichlet) = true
_linear_bc(::Neumann) = true
_linear_bc(::Interface) = true

_linear_bcs(bcs::Tuple) = all(pair -> _linear_bc(pair[1]) && _linear_bc(pair[2]), bcs)

# Sign of a mirror BC's ghost relative to its source cell. The host fill of a
# FunctionBC never asks; the batched device launch does, for every face it is
# handed, and a callback cannot run inside one.
_bc_sign(::Periodic) = 1
_bc_sign(::Dirichlet) = -1
_bc_sign(::Neumann) = 1
_bc_sign(::FunctionBC) = throw(
    ArgumentError(
        "FunctionBC runs on the host loops only; a packed field on a GPU backend " *
        "cannot call it",
    ),
)

# Forest face-pass capability gate: a physical BC must have a ghost fill the forest
# passes can run before it may back a BlockForest boundary — erroring at construction
# beats silently unfilled ghosts.
_require_face_bc(::Dirichlet) = nothing
_require_face_bc(::Neumann) = nothing
_require_face_bc(::FunctionBC) = nothing
function _require_face_bc(bc::AbstractBC)
    throw(
        ArgumentError(
            "$(nameof(typeof(bc))) has no forest face-pass implementation; define " *
            "_bc_sign, _linear_bc, _offset_ghost!, and _require_face_bc methods to " *
            "support it on a BlockForest",
        ),
    )
end

# Whether any face is an Interface — i.e. the grid is a forest leaf whose
# cross-block ghost values are external inputs, so a stencil's adjoint must
# scatter cotangents into them instead of shortcutting through the forward
# action. Constant-folds: the BC types are grid type parameters.
_has_interface(g::AbstractGrid) =
    any(pair -> pair[1] isa Interface || pair[2] isa Interface, boundary_conditions(g))

#--------------------------------------------------------------------------------# Face geometry
#
# Every ghost sweep in the package answers "which padded index is that layer?" with
# the functions below, one dimension at a time. Two conventions, each written once:
#
#   1. Padding. An array holds h ghost layers, n interior cells, h ghost layers:
#      interior cell a is index h + a.
#   2. The face. Layers are counted outward from a face — layer 1 touches it — on
#      its ghost side and on its interior side alike, so the low face (side = -1)
#      and the high face (side = +1) share one formula.
#
# With h = 2 and n = 4 (dotted cells are ghosts; numbers are layers from each face):
#
#       index       1     2     3     4     5     6     7     8
#               ┌┄┄┄┄┄┬┄┄┄┄┄┼─────┬─────┬─────┬─────┼┄┄┄┄┄┬┄┄┄┄┄┐
#     low face  ┆  2  ┆  1  │  1  │  2  │     │     │     ┆     ┆
#     high face ┆     ┆     │     │     │  2  │  1  │  1  ┆  2  ┆
#               └┄┄┄┄┄┴┄┄┄┄┄┼─────┴─────┴─────┴─────┼┄┄┄┄┄┴┄┄┄┄┄┘
#                           ↑ low face              ↑ high face
#
# Ghost layer 2 of the low face is index 1 and mirrors interior layer 2, index 4; on
# the high face it is index 8 and mirrors index 5. Under `Periodic` a ghost layer
# takes the same interior layer counted from the *opposite* face: 1 ← 5 and 8 ← 4.

# Layer k, counted outward from the face on `side`, as a padded index ...
@inline _ghost_layer(side, k, h, n) = side == -1 ? h + 1 - k : h + n + k
@inline _interior_layer(side, k, h, n) = side == -1 ? h + k : h + n + 1 - k
# ... and back: which ghost layer padded index i is.
@inline _which_ghost_layer(side, i, h, n) = side == -1 ? h + 1 - i : i - h - n

# All h layers on one side of a face, as an ascending index range.
@inline _ghost_layers(side, h, n) = side == -1 ? (1:h) : ((h + n + 1):(2h + n))
@inline _interior_layers(side, h, n) = side == -1 ? ((h + 1):(2h)) : ((n + 1):(n + h))

# The interior layer a mirror BC's ghost layer k takes its value from: its image
# across the face, or under Periodic the wrap described above.
@inline _source_layer(::AbstractBC, side, k, h, n) = _interior_layer(side, k, h, n)
@inline _source_layer(::Periodic, side, k, h, n) = _interior_layer(-side, k, h, n)

# Type-stable slab view along compile-time dimension D (selectdim with a runtime
# dimension boxes the view type, which would allocate inside hot mul! loops).
@inline function _dimslice(data::AbstractArray{<:Any,N}, ::Val{D}, r) where {N,D}
    return view(data, ntuple(d -> d == D ? r : Colon(), Val(N))...)
end

#--------------------------------------------------------------------------------# Ghost fill

"""
    apply_bc!(data, g::AbstractGrid) -> data

Fill all ghost layers of the halo-padded array `data` from the grid's boundary
conditions: the homogeneous part of the mirror BCs (periodic wrap, Dirichlet
antisymmetric mirror, Neumann symmetric mirror) and the callback of a
[`FunctionBC`](@ref). Dimensions are filled in order `1:N`, so corner ghosts are
consistent ghost-of-ghost values.

See also: [`fold_bc!`](@ref).
"""
function apply_bc!(data::AbstractArray{<:Any,N}, g::AbstractGrid{N}) where {N}
    _apply_bc_dims!(data, g, Val(1), boundary_conditions(g))
    return data
end

function _apply_bc_dims!(data, g, ::Val{D}, bcs::Tuple) where {D}
    arrays = (data,)
    _fill_dim!(arrays, arrays, Val(D), first(bcs), halo_width(g)[D], local_size(g)[D])
    return _apply_bc_dims!(data, g, Val(D + 1), Base.tail(bcs))
end
_apply_bc_dims!(data, g, ::Val, ::Tuple{}) = nothing

# One dimension's fill, over the arrays whose low face (`los`) and whose high face
# (`his`) lie on the boundary: the one array of a single grid, or the boundary leaves
# of a forest (`_fill_bcfaces_dims!`). The only place the order within a dimension
# is written down:
#
#   1. Mirror BCs, one layer at a time outward, low face then high. Layers outermost
#      because a halo wider than the interior (h > n) makes layer k's source a ghost
#      the opposite face filled at an earlier layer.
#   2. Whole-face fills (a FunctionBC callback), low face then high.
function _fill_dim!(los, his, dim::Val, bcs::Tuple{AbstractBC,AbstractBC}, h::Int, n::Int)
    (lo, hi) = bcs
    for k ∈ 1:h
        for a ∈ los
            _fill_ghost!(a, dim, _ghost_layer(-1, k, h, n), lo, _source_layer(lo, -1, k, h, n))
        end
        for a ∈ his
            _fill_ghost!(a, dim, _ghost_layer(1, k, h, n), hi, _source_layer(hi, 1, k, h, n))
        end
    end
    for a ∈ los
        _fill_face!(a, dim, Val(-1), lo, h, n)
    end
    for a ∈ his
        _fill_face!(a, dim, Val(1), hi, h, n)
    end
    return nothing
end

# Step 1, one layer: ghost = sign · source.
function _fill_ghost!(data, dim::Val, ghost::Int, bc::AbstractBC, source::Int)
    dst = _dimslice(data, dim, ghost:ghost)
    src = _dimslice(data, dim, source:source)
    dst .= _bc_sign(bc) .* src
    return nothing
end
# Interface faces are filled by halo_update!, a FunctionBC face in step 2.
_fill_ghost!(data, ::Val, ghost::Int, ::Interface, source::Int) = nothing
_fill_ghost!(data, ::Val, ghost::Int, ::FunctionBC, source::Int) = nothing

# Step 2: nothing to do for a BC that fills layer by layer.
_fill_face!(data, ::Val, ::Val, ::AbstractBC, h::Int, n::Int) = nothing

#--------------------------------------------------------------------------------# Callback face fill
#
# A FunctionBC fills a whole face in one call. Its callback gets two views of the
# same shape, every ghost layer and the h interior layers nearest the face, each
# ordered outward from the face so that `ghost[k]` is the mirror image of
# `interior[k]` on the low and the high side alike. In the h = 2, n = 4 picture above:
#
#     low face    ghost = indices 2, 1     interior = indices 3, 4
#     high face   ghost = indices 7, 8     interior = indices 6, 5
#
# Transverse dimensions span the full padded extent; the docstring states what the
# callback may assume about the ghost cells in it.
function _fill_face!(
    data, dim::Val{D}, side::Val{S}, bc::FunctionBC, h::Int, n::Int
) where {D,S}
    (ghost, inner) = _face_views(data, dim, side, h, n)
    bc.f(ghost, inner, D, S)
    return nothing
end

# The side is a `Val`, not an `Int`, so each method returns one concrete pair of view
# types: the low side reverses its ghost range and the high side its interior range,
# and choosing between them in a runtime branch makes both views a `Union` that is
# boxed on every call (64 B per view, per face, per fill).
@inline _face_views(data, dim::Val, ::Val{-1}, h::Int, n::Int) = (
    _dimslice(data, dim, reverse(_ghost_layers(-1, h, n))),
    _dimslice(data, dim, _interior_layers(-1, h, n)),
)
@inline _face_views(data, dim::Val, ::Val{1}, h::Int, n::Int) = (
    _dimslice(data, dim, _ghost_layers(1, h, n)),
    _dimslice(data, dim, reverse(_interior_layers(1, h, n))),
)

#--------------------------------------------------------------------------------# Adjoint fold

"""
    fold_bc!(data, g::AbstractGrid) -> data

Exact discrete adjoint of [`apply_bc!`](@ref): fold each ghost value back into its
mirror/wrap source cell with the same sign, then zero all ghost layers. Dimensions
are folded in reverse order `N:1`, transposing the fill order exactly.
"""
function fold_bc!(data::AbstractArray{<:Any,N}, g::AbstractGrid{N}) where {N}
    _fold_bc_dims!(data, g, Val(1), boundary_conditions(g))
    return data
end

function _fold_bc_dims!(data, g, ::Val{D}, bcs::Tuple) where {D}
    _fold_bc_dims!(data, g, Val(D + 1), Base.tail(bcs))
    arrays = (data,)
    _fold_dim!(arrays, arrays, Val(D), first(bcs), halo_width(g)[D], local_size(g)[D])
    return nothing
end
_fold_bc_dims!(data, g, ::Val, ::Tuple{}) = nothing

# One dimension's fold over the same array sets as `_fill_dim!`, whose step 1 it
# transposes. There is no step 2: a whole-face fill has no transpose, and
# `_fold_ghost!` throws for the one BC that has one.
function _fold_dim!(los, his, dim::Val, bcs::Tuple{AbstractBC,AbstractBC}, h::Int, n::Int)
    (lo, hi) = bcs
    for k ∈ 1:h
        for a ∈ los
            _fold_ghost!(a, dim, _ghost_layer(-1, k, h, n), lo, _source_layer(lo, -1, k, h, n))
        end
        for a ∈ his
            _fold_ghost!(a, dim, _ghost_layer(1, k, h, n), hi, _source_layer(hi, 1, k, h, n))
        end
    end
    return nothing
end

function _fold_ghost!(data, dim::Val, ghost::Int, bc::AbstractBC, source::Int)
    dst = _dimslice(data, dim, ghost:ghost)
    src = _dimslice(data, dim, source:source)
    src .+= _bc_sign(bc) .* dst
    fill!(dst, zero(eltype(data)))
    return nothing
end
# Interface faces are folded by halo_update_adjoint!, not the homogeneous adjoint.
_fold_ghost!(data, ::Val, ghost::Int, ::Interface, source::Int) = nothing
_fold_ghost!(data, ::Val, ghost::Int, ::FunctionBC, source::Int) = throw(
    ArgumentError("FunctionBC is an arbitrary callback: it has no adjoint to fold"),
)

#--------------------------------------------------------------------------------# Ghost zeroing

# Per-dimension `(halo, local size)` pairs — the shrinking tuple every ghost-region
# recursion below dispatches on. `Val(N)` off the grid type keeps it inferred.
function _halo_extents(g::AbstractGrid{N}) where {N}
    return ntuple(d -> (halo_width(g)[d], local_size(g)[d]), Val(N))
end

"""
    zero_ghosts!(data, g::AbstractGrid) -> data

Set every ghost cell of the halo-padded array `data` to zero.
"""
function zero_ghosts!(data::AbstractArray{<:Any,N}, g::AbstractGrid{N}) where {N}
    _zero_ghosts_dims!(data, Val(1), _halo_extents(g))
    return data
end

# Recurse on a shrinking `(halo, size)` pair tuple with an empty-tuple base case —
# the same idiom as `_apply_bc_dims!`. Terminating on `Base.tail`/`Tuple{}` (rather
# than a `D > N` guard over a grid forwarded unchanged) is what keeps Julia
# specializing every level, so the ghost-slab fills allocate nothing; the earlier
# grid-forwarding form boxed its argument each recursion — a per-leaf cost in the
# forest adjoint gather's zero_ghosts!.
function _zero_ghosts_dims!(data::AbstractArray{<:Any,N}, ::Val{D}, hn::Tuple) where {N,D}
    h, n = first(hn)
    fill!(_dimslice(data, Val(D), _ghost_layers(-1, h, n)), zero(eltype(data)))
    fill!(_dimslice(data, Val(D), _ghost_layers(1, h, n)), zero(eltype(data)))
    return _zero_ghosts_dims!(data, Val(D + 1), Base.tail(hn))
end
_zero_ghosts_dims!(::AbstractArray, ::Val, ::Tuple{}) = nothing

"""
    zero_bc_ghosts!(data, g::AbstractGrid) -> data

Zero exactly the ghost cells [`fold_bc!`](@ref) folds — every non-[`Interface`](@ref)
face, whole slabs, corners included. `Interface` faces are left untouched: they carry
neighbour-owned cotangents that belong to `halo_update_adjoint!` / the distributed
reduction, not to the homogeneous adjoint.

The complement of [`zero_ghosts!`](@ref), which clears every ghost including
`Interface`. Used by [`adjoint_gather!`](@ref) to drop a running total's stale
foldable ghosts before an accumulating gather, so `fold_bc!` sees only that call's
contribution.
"""
function zero_bc_ghosts!(data::AbstractArray{<:Any,N}, g::AbstractGrid{N}) where {N}
    hnb = ntuple(
        d -> (halo_width(g)[d], local_size(g)[d], boundary_conditions(g)[d]), Val(N)
    )
    _zero_bc_ghosts_dims!(data, Val(1), hnb)
    return data
end

# Shrinking-tuple recursion for the same reason `_zero_ghosts_dims!` uses one: a
# forwarded grid boxes at every level and allocates per call.
function _zero_bc_ghosts_dims!(data::AbstractArray{<:Any,N}, ::Val{D}, hnb::Tuple) where {N,D}
    h, n, (lo, hi) = first(hnb)
    _zero_bc_face!(data, Val(D), _ghost_layers(-1, h, n), lo)
    _zero_bc_face!(data, Val(D), _ghost_layers(1, h, n), hi)
    return _zero_bc_ghosts_dims!(data, Val(D + 1), Base.tail(hnb))
end
_zero_bc_ghosts_dims!(::AbstractArray, ::Val, ::Tuple{}) = nothing

# Interface faces are folded by halo_update_adjoint!, so their slabs must survive.
_zero_bc_face!(::AbstractArray, ::Val, layers, ::Interface) = nothing
function _zero_bc_face!(data, dim::Val, layers, ::AbstractBC)
    fill!(_dimslice(data, dim, layers), zero(eltype(data)))
    return nothing
end

#--------------------------------------------------------------------------------# Inhomogeneous ghost offsets

# Writes the affine ghost offsets of the full (inhomogeneous) boundary fill into a
# ZEROED padded array: Dirichlet ghosts get 2·value, Neumann ghosts get
# (2k-1)·Δ·flux at layer k, periodic ghosts stay zero. Sweeping a raw stencil over
# the result yields the boundary lift `b` of the affine split L(x) = A·x + b; see
# `boundary_rhs`.
function fill_bc_inhomogeneous!(data::AbstractArray{<:Any,N}, g::AbstractGrid{N}) where {N}
    _fill_inhomogeneous_dims!(data, g, Val(1), boundary_conditions(g))
    return data
end

function _fill_inhomogeneous_dims!(data, g, ::Val{D}, bcs::Tuple) where {D}
    lo, hi = first(bcs)
    h = halo_width(g)[D]
    n = local_size(g)[D]
    for k in 1:h
        _offset_ghost!(data, Val(D), _ghost_layer(-1, k, h, n), lo, spacing(g)[D], k)
        _offset_ghost!(data, Val(D), _ghost_layer(1, k, h, n), hi, spacing(g)[D], k)
    end
    return _fill_inhomogeneous_dims!(data, g, Val(D + 1), Base.tail(bcs))
end
_fill_inhomogeneous_dims!(data, g, ::Val, ::Tuple{}) = nothing

_offset_ghost!(data, ::Val, ghost::Int, ::Periodic, Δ, k::Int) = nothing
_offset_ghost!(data, ::Val, ghost::Int, ::Interface, Δ, k::Int) = nothing
_offset_ghost!(data, ::Val, ghost::Int, ::FunctionBC, Δ, k::Int) = throw(
    ArgumentError("FunctionBC is an arbitrary callback: it has no affine lift"),
)
function _offset_ghost!(data, dim::Val, ghost::Int, bc::Dirichlet, Δ, k::Int)
    iszero(bc.value) && return nothing
    dst = _dimslice(data, dim, ghost:ghost)
    dst .= 2 .* bc.value
    return nothing
end
function _offset_ghost!(data, dim::Val, ghost::Int, bc::Neumann, Δ, k::Int)
    iszero(bc.flux) && return nothing
    dst = _dimslice(data, dim, ghost:ghost)
    dst .= (2 * k - 1) .* Δ .* bc.flux
    return nothing
end
