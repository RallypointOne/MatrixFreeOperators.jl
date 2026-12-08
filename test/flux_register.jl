using MatrixFreeOperators: leaf_grid, nleaves, _block_array

# A scalar conservation law u_t + ∇·f(u) = 0 stepped the way a shock-capturing code
# steps it on the forest: ConservativeLimited ghosts (two layers), MUSCL-minmod
# reconstruction, Rusanov face fluxes, SSP-RK2, and the coarse–fine fluxes deposited
# per stage with their RK weights and refluxed after the step.
struct ScalarLaw{F,S}
    flux::F        # (u, d) -> f_d(u)
    speed::S       # (u, d) -> |f_d'(u)|
end

_mm(a, b) = a * b > 0 ? (abs(a) < abs(b) ? a : b) : zero(a)

function residual!(du, u, bf, law::ScalarLaw, reg, weight)
    halo_update!(u, bf, ConservativeLimited())
    apply_bc!(u, bf)
    (h, n) = (bf.halo, bf.blocksize)
    for i ∈ 1:nleaves(bf)
        a = _block_array(u, i)
        r = _block_array(du, i)
        Δ = spacing(leaf_grid(bf, i))
        fill!(r, 0.0)
        for d ∈ 1:2
            e = CartesianIndex(ntuple(t -> t == d ? 1 : 0, 2))
            # face m along d sits between padded cells h+m-1 and h+m
            faces = CartesianIndices(ntuple(t -> t == d ? (1:(n[t] + 1)) : (1:n[t]), 2))
            F = map(faces) do J
                IR = CartesianIndex(ntuple(t -> h[t] + J[t], 2))
                IL = IR - e
                uL = a[IL] + _mm(a[IR] - a[IL], a[IL] - a[IL - e]) / 2
                uR = a[IR] - _mm(a[IR + e] - a[IR], a[IR] - a[IL]) / 2
                λ = max(law.speed(uL, d), law.speed(uR, d))
                (law.flux(uL, d) + law.flux(uR, d)) / 2 - λ * (uR - uL) / 2
            end
            for J ∈ CartesianIndices(ntuple(t -> 1:n[t], 2))
                I = CartesianIndex(ntuple(t -> h[t] + J[t], 2))
                r[I] -= (F[J + e] - F[J]) / Δ[d]
            end
            if reg !== nothing
                lo = ntuple(t -> t == d ? (1:1) : (1:n[t]), 2)
                hi = ntuple(t -> t == d ? ((n[t] + 1):(n[t] + 1)) : (1:n[t]), 2)
                store_flux!(reg, i, d, -1, view(F, lo...); weight)
                store_flux!(reg, i, d, 1, view(F, hi...); weight)
            end
        end
    end
    return du
end

function ssprk2!(u, bf, law, dt, reg)
    (h, n) = (bf.halo, bf.blocksize)
    box = CartesianIndices(ntuple(d -> (h[d] + 1):(h[d] + n[d]), 2))
    u0 = copy(u)
    du = similar(u)
    residual!(du, u, bf, law, reg, 1 / 2)
    foreach(i -> foreach(I -> _block_array(u, i)[I] += dt * _block_array(du, i)[I], box), 1:nleaves(bf))
    residual!(du, u, bf, law, reg, 1 / 2)
    for i ∈ 1:nleaves(bf)
        (a, a0, r) = (_block_array(u, i), _block_array(u0, i), _block_array(du, i))
        foreach(I -> a[I] = (a0[I] + a[I] + dt * r[I]) / 2, box)
    end
    reg === nothing || reflux!(u, reg, dt)
    return u
end

function mass(u, bf)
    (h, n) = (bf.halo, bf.blocksize)
    box = CartesianIndices(ntuple(d -> (h[d] + 1):(h[d] + n[d]), 2))
    return sum(i -> prod(spacing(leaf_grid(bf, i))) * sum(I -> _block_array(u, i)[I], box), 1:nleaves(bf))
end

function forest(ncells, refine)
    base = CartesianGrid(
        ((0.0, 1.0), (0.0, 1.0)), (ncells, ncells); halo=(2, 2),
        bc=((Periodic(), Periodic()), (Periodic(), Periodic())),
    )
    bf = BlockForest(base; blocksize=(8, 8), maxlevel=1)
    refine === nothing || refine!(bf, refine)
    return bf
end

function initial(bf, f)
    u = scalar_field(bf)
    for i ∈ 1:nleaves(bf)
        lg = leaf_grid(bf, i)
        b = _block_array(u, i)
        foreach(I -> b[I] = f(cell_center(lg, I)), CartesianIndices(b))
    end
    return u
end

# Sample a forest solution at points (each point lies in exactly one leaf).
function sample(u, bf, x)
    for i ∈ 1:nleaves(bf)
        lg = leaf_grid(bf, i)
        ext = lg.extent
        all(d -> ext[d][1] ≤ x[d] < ext[d][2], 1:2) || continue
        J = ntuple(d -> bf.halo[d] + floor(Int, (x[d] - ext[d][1]) / spacing(lg)[d]) + 1, 2)
        return _block_array(u, i)[J...]
    end
    error("point $x outside the forest")
end

@testset "FluxRegister refluxing" begin
    @testset "advected blob through a static coarse–fine patch" begin
        adv = ScalarLaw((u, d) -> (d == 1 ? 1.0 : 0.5) * u, (u, d) -> d == 1 ? 1.0 : 0.5)
        patch(x) = 0.25 < x[1] < 0.75 && 0.25 < x[2] < 0.75
        blob(x) = 1 + exp(-60 * ((x[1] - 0.3)^2 + (x[2] - 0.35)^2))
        runs = map((true, false)) do with_reflux
            bf = forest(32, patch)
            u = initial(bf, blob)
            reg = with_reflux ? FluxRegister(u) : nothing
            m0 = mass(u, bf)
            dt = 0.4 / 64
            foreach(_ -> ssprk2!(u, bf, adv, dt, reg), 1:80)
            (m0, mass(u, bf))
        end
        ((m0, m1), (n0, n1)) = runs
        @info "advection mass drift" with_reflux = (m1 - m0) / m0 without = (n1 - n0) / n0
        @test abs(m1 - m0) ≤ 1e-13 * m0
        @test abs(n1 - n0) > 1e-8 * n0
    end

    @testset "Burgers shock crossing both coarse–fine faces" begin
        # A right-moving shock enters a refined band (x ∈ [1/4, 3/4]) and leaves it on
        # the far side. The solution is y-independent, so compare against uniform runs
        # at the band's and at the base resolution.
        burgers = ScalarLaw((u, d) -> d == 1 ? u^2 / 2 : zero(u), (u, d) -> d == 1 ? abs(u) : zero(u))
        pulse(x) = (1 / 16 < x[1] < 3 / 16) ? 1.0 : 0.0    # edges on coarse faces: same mass on every grid
        band(x) = 0.3 < x[1] < 0.7
        # exact shock position once the rarefaction catches it (t > 1/4): 1/16 + √(t/4)
        dt = 0.2 / 64
        evolve(bf, T; reflux=false) = begin
            u = initial(bf, pulse)
            reg = reflux ? FluxRegister(u) : nothing
            foreach(_ -> ssprk2!(u, bf, burgers, dt, reg), 1:round(Int, T / dt))
            u
        end
        xs = map(k -> SVector((k - 0.5) / 64, 0.5), 1:64)
        for T ∈ (1.2, 2.6)                        # shock inside the band, then past it
            bfa = forest(32, band)
            @test !bfa.forest.uniform[]
            ua0 = initial(bfa, pulse)
            ua = evolve(bfa, T; reflux=true)
            (bff, bfc) = (forest(64, nothing), forest(32, nothing))
            (uf, uc) = (evolve(bff, T), evolve(bfc, T))
            (a, f, c) = map(((u, bf),) -> map(x -> sample(u, bf, x), xs), ((ua, bfa), (uf, bff), (uc, bfc)))
            errA = sum(abs, a .- f) / 64
            errC = sum(abs, c .- f) / 64
            shock(v) = (k = findlast(>(maximum(v) / 2), v); xs[k][1])
            xexact = 1 / 16 + sqrt(T / 4)
            @info "Burgers at T = $T vs uniform-fine reference (L1)" amr = errA uniform_coarse = errC shock_amr = shock(a) shock_fine = shock(f) shock_coarse = shock(c) xexact max = maximum(a) min = minimum(a) massdrift = mass(ua, bfa) - mass(ua0, bfa)
            @test abs(mass(ua, bfa) - mass(ua0, bfa)) ≤ 1e-13
            # No reflections or overshoot from the interfaces: bounded like the exact
            # solution, shock where the fine reference puts it, error no worse than
            # never refining at all.
            @test maximum(a) ≤ 1 + 1e-12
            @test minimum(a) ≥ -1e-12
            @test abs(shock(a) - shock(f)) ≤ 1 / 32
            @test errA ≤ errC * (1 + 1e-6)
        end
    end

    @testset "each coarse face cell pairs with the fine faces over it (3D)" begin
        # Total mass cannot see a mis-paired face: any permutation of which fine faces
        # feed which coarse cell sums the same. So deposit a flux that is linear in
        # position on both sides. The average over the 4 fine faces of a coarse face
        # cell is then the coarse value exactly, so a correct reflux! changes nothing,
        # while a wrong quadrant or fine pair leaves an O(1) correction.
        base = CartesianGrid(
            ntuple(_ -> (0.0, 1.0), 3), (16, 16, 16); halo=(2, 2, 2),
            bc=ntuple(_ -> (Periodic(), Periodic()), 3),
        )
        bf = BlockForest(base; blocksize=(4, 4, 4), maxlevel=1)
        refine!(bf, x -> all(c -> 0.25 < c < 0.75, x))     # inner 2×2×2 roots: no C/F face wraps
        u = initial(bf, _ -> 1.0)
        u0 = copy(u)
        reg = FluxRegister(u)
        g(x) = 1 + 2 * x[1] - 3 * x[2] + 5 * x[3]
        (h, n) = (bf.halo, bf.blocksize)
        for i ∈ 1:nleaves(bf), d ∈ 1:3, side ∈ (-1, 1)
            lg = leaf_grid(bf, i)
            # a face center is the center of the interior cell behind it, moved half a cell out
            half = SVector(ntuple(t -> t == d ? side * spacing(lg)[t] / 2 : 0.0, 3))
            layer = side == -1 ? h[d] + 1 : h[d] + n[d]
            F = map(CartesianIndices(ntuple(t -> t == d ? (1:1) : (1:n[t]), 3))) do J
                I = CartesianIndex(ntuple(t -> t == d ? layer : h[t] + J[t], 3))
                g(cell_center(lg, I) + half)
            end
            store_flux!(reg, i, d, side, F)
        end
        reflux!(u, reg, 1.0)
        change = maximum(i -> maximum(abs, _block_array(u, i) .- _block_array(u0, i)), 1:nleaves(bf))
        @info "linear-flux reflux" cf_faces = length(reg.faces) max_change = change
        @test length(reg.faces) == 96       # 6 sides × 4 coarse leaves × 4 fine leaves each
        @test change ≤ 1e-12
    end
end
