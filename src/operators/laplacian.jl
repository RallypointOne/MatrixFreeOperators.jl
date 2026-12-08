#--------------------------------------------------------------------------------# Laplacian

"""
    laplacian_stencil(u, I::CartesianIndex, inv_h2::NTuple) -> (uc, lap)

Per-cell second-order central Laplacian stencil: returns the center value `uc`
and the Laplacian `lap = Σ_d (u[I-δd] - 2uc + u[I+δd]) / Δd²`. This is the single
stencil body — the built-in [`Laplacian`](@ref) leaf calls it, and custom fused
operators (§4a of the design) must reuse it so the numerical definition never
forks. Ghost layers of `u` must be filled before calling.

### Examples

```julia
uc, lap = laplacian_stencil(u.data, CartesianIndex(2, 2), inv.(spacing(g) .^ 2))
```
"""
@inline function laplacian_stencil(
    u::AbstractArray{<:Any,N}, I::CartesianIndex{N}, inv_h2::NTuple{N}
) where {N}
    uc = @inbounds u[I]
    terms = ntuple(Val(N)) do d
        δ = _unitindex(Val(N), d)
        @inbounds (u[I - δ] - 2 * uc + u[I + δ]) * inv_h2[d]
    end
    return (uc, sum(terms))
end

@inline _lap_at(u, I, inv_h2) = laplacian_stencil(u, I, inv_h2)[2]

"""
    laplacian_7pt_noflux(u, c, i, j, k, nx, ny, nz, sy, sz, ihx, ihy, ihz) -> (uc, lap)

Flat, ghost-free 3D 7-point no-flux (homogeneous Neumann) Laplacian on a column-major
vector `u` at linear index `c` with subscripts `(i, j, k)`; boundary cells drop the missing
face flux. `sy`/`sz` are the `y`/`z` strides (`nx`, `nx*ny`) and `ihx`/`ihy`/`ihz` the inverse
squared spacings. Returns the center value `uc` alongside `lap`, since fused callers need both.

The sanctioned escape-hatch stencil for *fused* custom operators (§4a): unlike
[`laplacian_stencil`](@ref) it needs no halo, so it composes a differential stencil with
pointwise terms in a single `@kernel` over the flat solver state. Numerically identical to the
ghost-based `Laplacian` leaf under homogeneous Neumann — `(u[c+1] - uc)·ih` equals the leaf's
`(u[I+δ] - 2uc + ghost)·ih` with the mirror ghost `= uc` — a parity locked by tests.

### Examples

```julia
uc, lap = laplacian_7pt_noflux(u, c, i, j, k, nx, ny, nz, nx, nx * ny, ihx, ihy, ihz)
```
"""
@inline function laplacian_7pt_noflux(u, c, i, j, k, nx, ny, nz, sy, sz, ihx, ihy, ihz)
    @inbounds begin
        uc = u[c]
        lap = zero(eltype(u))
        i > 1  && (lap += (u[c - 1]  - uc) * ihx)
        i < nx && (lap += (u[c + 1]  - uc) * ihx)
        j > 1  && (lap += (u[c - sy] - uc) * ihy)
        j < ny && (lap += (u[c + sy] - uc) * ihy)
        k > 1  && (lap += (u[c - sz] - uc) * ihz)
        k < nz && (lap += (u[c + sz] - uc) * ihz)
    end
    return uc, lap
end

"""
    Laplacian(grid)

Matrix-free Laplacian (∇²) leaf bound to `grid`. Construct with
[`laplacian`](@ref).
"""
struct Laplacian{G<:AbstractGrid} <: AbstractOperator
    grid::G
end

"""
    laplacian(g::AbstractGrid) -> Laplacian

Build a matrix-free Laplacian operator (∇²) bound to `g`, discretized with
second-order central differences. Acts componentwise on any element type, so the
same operator serves scalar and `SVector`-valued fields. Exactly self-adjoint
under the homogeneous ghost fills of all built-in boundary conditions.

### Examples

```julia
g = CartesianGrid(((0.0, 2π),), (64,); bc=((Periodic(), Periodic()),))
u = set!(x -> sin(x[1]), scalar_field(g))
Δu = laplacian(g) * u            # ≈ -u
```

See also: [`gradient`](@ref), [`divergence`](@ref), [`laplacian_stencil`](@ref).
"""
laplacian(g::AbstractGrid) = Laplacian(g)

islinear(L::Laplacian) = _linear_grid(L.grid)
isconstant(::Laplacian) = true
isselfadjoint(L::Laplacian) = _selfadjoint_grid(L.grid)
shares_exchange(::Laplacian) = true
operator_grid(L::Laplacian) = L.grid
adjoint_operator(L::Laplacian) = isselfadjoint(L) ? L : AdjointOp(L)

function apply!(y::Field, L::Laplacian, x::Field, g::AbstractGrid, α, β)
    halo_update!(x, g)
    apply_bc!(x)
    return _apply_raw!(y, L, x, g, α, β)
end

function _apply_raw!(y::Field, ::Laplacian, x::Field, g::AbstractGrid, α, β)
    inv_h2 = _inv_spacing2(g)
    yi = interior(y)
    if iszero(β)
        yi .= α .* _lap_at.(Ref(x.data), interior(g), Ref(inv_h2))
    else
        yi .= α .* _lap_at.(Ref(x.data), interior(g), Ref(inv_h2)) .+ β .* yi
    end
    return y
end

# Adjoint gather of the Laplacian: the flipped stencil is itself (symmetric
# weights), bounds-masked so only interior cotangents contribute.
@inline function _lap_adjoint_gather(
    ȳ::AbstractArray{<:Any,N}, J::CartesianIndex{N}, inv_h2::NTuple{N}
) where {N}
    terms = ntuple(Val(N)) do d
        δ = _unitindex(Val(N), d)
        (_maskedget(ȳ, J - δ) - 2 * _maskedget(ȳ, J) + _maskedget(ȳ, J + δ)) * inv_h2[d]
    end
    return sum(terms)
end

function apply_adjoint!(x̄::Field, L::Laplacian, ȳ::Field, g::AbstractGrid, α, β)
    # On an all-physical-BC grid the homogeneous fill makes the interior→interior
    # map symmetric, so the forward action IS the adjoint. A forest leaf's
    # Interface ghosts are external inputs: the mechanical transpose must scatter
    # cotangents into them for halo_update_adjoint! to fold across blocks.
    _forward_is_adjoint(g) && return apply!(x̄, L, ȳ, g, α, β)
    inv_h2 = _inv_spacing2(g)
    gather = let inv_h2 = inv_h2
        (u, J) -> _lap_adjoint_gather(u, J, inv_h2)
    end
    return adjoint_gather!(x̄, ȳ, gather, α, β)
end

Adapt.adapt_structure(to, L::Laplacian) = Laplacian(Adapt.adapt(to, L.grid))
