using MatrixFreeOperators: leaf_grid, nleaves, _block_array, block

# Two-component conserved state on a refined 2D forest with a two-layer halo — the
# configuration a MUSCL sweep on SVector Euler state actually runs.
function conservative_forest(; halo=(2, 2))
    base = CartesianGrid(
        ((0.0, 1.0), (0.0, 1.0)), (16, 16); halo,
        bc=((Neumann(), Neumann()), (Neumann(), Neumann())),
    )
    bf = BlockForest(base; blocksize=(8, 8), maxlevel=2)
    refine!(bf, x -> x[1] < 0.5 && x[2] < 0.5)
    return bf
end

function fill_from!(u, bf, f)
    for i ∈ 1:nleaves(bf)
        lg = leaf_grid(bf, i)
        b = _block_array(u, i)
        foreach(I -> b[I] = f(cell_center(lg, I)), CartesianIndices(b))
    end
    return u
end

# Inter-block face ghosts (no corners, no physical-boundary ghosts) of every leaf,
# as (leaf, padded index, cell center) triples.
function interface_ghosts(bf)
    (h, n) = (bf.halo, bf.blocksize)
    out = Tuple{Int,CartesianIndex{2},SVector{2,Float64}}[]
    for i ∈ 1:nleaves(bf)
        lg = leaf_grid(bf, i)
        for I ∈ CartesianIndices(ntuple(d -> 1:(n[d] + 2h[d]), 2))
            inside = map(d -> h[d] < I[d] ≤ h[d] + n[d], (1, 2))
            count(inside) == 1 || continue
            x = cell_center(lg, I)
            all(xd -> 0 < xd < 1, x) || continue
            push!(out, (i, I, x))
        end
    end
    return out
end

@testset "ConservativeLimited coarse–fine ghost fill" begin
    bf = conservative_forest()
    @test !bf.forest.uniform[]
    u = BlockField([zeros(SVector{2,Float64}, 12, 12) for _ ∈ 1:nleaves(bf)], bf)

    @testset "default fill refuses a wide halo on a refined forest" begin
        err = try
            halo_update!(u, bf)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("ConservativeLimited", sprint(showerror, err))
    end

    @testset "linear state: exact except the zero-slope tangential edge cells" begin
        lin(x) = SVector(1.0, 2.0 + 3x[1] + 5x[2])
        fill_from!(u, bf, lin)
        exact = map(i -> copy(_block_array(u, i)), 1:nleaves(bf))
        foreach(i -> MatrixFreeOperators.zero_ghosts!(block(u, i)), 1:nleaves(bf))
        halo_update!(u, bf, ConservativeLimited())
        errs = map(interface_ghosts(bf)) do (i, I, x)
            maximum(abs, _block_array(u, i)[I] - exact[i][I])
        end
        bad = count(>(1e-12), errs)
        @info "linear-state ghost fill" nghosts = length(errs) inexact = bad maxerr = maximum(errs)
        # Only the fine ghosts beside a coarse leaf's tangential edge lose their
        # tangential slope: 2 cells × 2 layers × one edge per fine face here — a
        # first-order error of ξ·slope = (1/4)·5·(1/16) at most.
        @test 0 < bad ≤ length(errs) ÷ 4
        @test maximum(errs) ≤ 0.25 * 5 / 16 + 1e-12
    end

    @testset "step across the interface: no new extrema, cell averages conserved" begin
        # A diagonal step cuts through coarse and fine leaves and both C/F faces.
        step(x) = x[1] + x[2] < 0.55 ? SVector(1.0, 0.1) : SVector(0.125, 1.0)
        fill_from!(u, bf, step)
        foreach(i -> MatrixFreeOperators.zero_ghosts!(block(u, i)), 1:nleaves(bf))
        halo_update!(u, bf, ConservativeLimited())
        vals = map(((i, I, _),) -> _block_array(u, i)[I], interface_ghosts(bf))
        lo = minimum(v -> v[1], vals)
        hi = maximum(v -> v[1], vals)
        @info "step ghost range (component 1)" lo hi
        @test lo ≥ 0.125 - 1e-14
        @test hi ≤ 1.0 + 1e-14
        @test all(v -> 0.1 - 1e-14 ≤ v[2] ≤ 1.0 + 1e-14, vals)
        # A coarse ghost over fine leaves is exactly the mean of the 4 fine cells.
        sched = MatrixFreeOperators._conservative_schedule(bf)
        @test !isempty(sched.faces)
        f = first(sched.faces)
        C = _block_array(u, f.coarse)
        F = _block_array(u, f.fine)
        I = first(CartesianIndices(MatrixFreeOperators._cf_coarse_ghost_box(f, bf.halo, bf.blocksize)))
        base = MatrixFreeOperators._cf_fine_base(f, I, bf.halo, bf.blocksize)
        @test C[I] ≈ sum(o -> F[base + o], CartesianIndices((0:1, 0:1))) / 4
    end
end
