using MatrixFreeOperators: leaf_grid, nleaves, _block_array

# Linear acoustics q = (p, u, v), q_t + A_x q_x + A_y q_y = 0 with unit impedance and
# sound speed: the smallest hyperbolic system with a wall condition (flip the normal
# velocity) that a FunctionBC must express and a mirror BC cannot.
_acoustic_flux(q, d) = d == 1 ? SVector(q[2], q[1], zero(q[1])) : SVector(q[3], zero(q[1]), q[1])
_rusanov(qL, qR, d) = (_acoustic_flux(qL, d) + _acoustic_flux(qR, d)) / 2 - (qR - qL) / 2

# One forward-Euler step of a first-order finite-volume sweep over every leaf.
function acoustic_step!(q, dq, bf, dt)
    halo_update!(q, bf, ConservativeLimited())
    apply_bc!(q, bf)
    (h, n) = (bf.halo, bf.blocksize)
    interior_box = CartesianIndices(ntuple(d -> (h[d] + 1):(h[d] + n[d]), 2))
    for i ∈ 1:nleaves(bf)
        a = _block_array(q, i)
        r = _block_array(dq, i)
        Δ = spacing(leaf_grid(bf, i))
        for I ∈ interior_box
            acc = zero(eltype(a))
            for d ∈ 1:2
                e = CartesianIndex(ntuple(t -> t == d ? 1 : 0, 2))
                acc -= (_rusanov(a[I], a[I + e], d) - _rusanov(a[I - e], a[I], d)) / Δ[d]
            end
            r[I] = acc
        end
    end
    for i ∈ 1:nleaves(bf)
        a = _block_array(q, i)
        r = _block_array(dq, i)
        foreach(I -> a[I] += dt * r[I], interior_box)
    end
    return q
end

function total(q, bf, c)
    (h, n) = (bf.halo, bf.blocksize)
    box = CartesianIndices(ntuple(d -> (h[d] + 1):(h[d] + n[d]), 2))
    return sum(1:nleaves(bf)) do i
        a = _block_array(q, i)
        prod(spacing(leaf_grid(bf, i))) * sum(I -> a[I][c], box)
    end
end

@testset "FunctionBC" begin
    @testset "views are ordered outward from the face on both sides" begin
        # Record which interior layer the callback mirrors into each ghost layer.
        tag = FunctionBC((g, i, d, s) -> (g .= i))
        g = CartesianGrid(((0.0, 1.0),), (6,); halo=(3,), bc=((tag, tag),))
        data = collect(1.0:12.0)            # padded: ghosts 1:3, interior 4:9, ghosts 10:12
        apply_bc!(data, g)
        @info "mirrored padded array" data
        @test data[1:3] == [6.0, 5.0, 4.0]  # ghost layer k ↔ interior layer k from the low face
        @test data[10:12] == [9.0, 8.0, 7.0]
    end

    @testset "reflecting walls conserve mass on a forest" begin
        wall = FunctionBC() do ghost, inner, d, side
            ghost .= map(q -> d == 1 ? SVector(q[1], -q[2], q[3]) : SVector(q[1], q[2], -q[3]), inner)
        end
        base = CartesianGrid(
            ((0.0, 1.0), (0.0, 1.0)), (16, 16); halo=(2, 2), bc=((wall, wall), (wall, wall)),
        )
        bf = BlockForest(base; blocksize=(8, 8), maxlevel=1)
        q = BlockField([zeros(SVector{3,Float64}, 12, 12) for _ ∈ 1:nleaves(bf)], bf)
        dq = similar(q)
        # An off-center pressure pulse that reaches every wall within the run.
        for i ∈ 1:nleaves(bf)
            lg = leaf_grid(bf, i)
            b = _block_array(q, i)
            foreach(CartesianIndices(b)) do I
                x = cell_center(lg, I)
                b[I] = SVector(1 + exp(-80 * ((x[1] - 0.3)^2 + (x[2] - 0.6)^2)), 0.0, 0.0)
            end
        end
        m0 = total(q, bf, 1)
        dt = 0.4 / 16
        foreach(_ -> acoustic_step!(q, dq, bf, dt), 1:60)
        m1 = total(q, bf, 1)
        @info "acoustic mass with reflecting walls" m0 m1 reldrift = (m1 - m0) / m0
        @test abs(m1 - m0) ≤ 1e-13 * m0
        # A mirror (Neumann) wall would keep the normal velocity and leak mass.
        leaky = CartesianGrid(
            ((0.0, 1.0), (0.0, 1.0)), (16, 16); halo=(2, 2),
            bc=((Neumann(), Neumann()), (Neumann(), Neumann())),
        )
        bfl = BlockForest(leaky; blocksize=(8, 8), maxlevel=1)
        ql = BlockField(map(i -> copy(_block_array(q, i)), 1:nleaves(bf)), bfl)
        foreach(_ -> acoustic_step!(ql, similar(ql), bfl, dt), 1:20)
        @test abs(total(ql, bfl, 1) - m1) > 1e-6 * m0
    end

    @testset "not linear: no adjoint fold" begin
        tag = FunctionBC((g, i, d, s) -> (g .= i))
        g = CartesianGrid(((0.0, 1.0),), (4,); halo=(1,), bc=((tag, tag),))
        @test_throws ArgumentError fold_bc!(zeros(6), g)
    end
end
