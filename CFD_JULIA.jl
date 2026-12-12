
# ============================================================
# 2D STEADY CONVECTION-DIFFUSION EQUATION
# FINITE VOLUME METHOD (FVM)
# FIRST ORDER UPWIND SCHEME
# CELL-CENTRED UNIFORM GRID
# ============================================================


# 1. IMPORT PACKAGES

using LinearAlgebra
using Plots
using DelimitedFiles


# ============================================================
# 2. INPUT PARAMETERS
# ============================================================

nx = 10
ny = 10

Lx = 1.0
Ly = 1.0

rho = 1.0
gamma = 1.4

u = 1.0
v = 1.0

# Boundary conditions

phi_left   = 100.0
phi_right  = 0.0
phi_bottom = 500.0
phi_top    = 20.0


# ============================================================
# 3. GRID GENERATION
# ============================================================

dx = Lx / nx
dy = Ly / ny

# Cell-centre coordinates

xc = ((0:nx-1) .+ 0.5) .* dx
yc = ((0:ny-1) .+ 0.5) .* dy

println("\nGRID INFORMATION")

println("dx = ", dx)
println("dy = ", dy)

println("x coordinates = ", xc)
println("y coordinates = ", yc)


# ============================================================
# 4. FACE MASS FLUXES
# ============================================================

F_e = rho * u * dy
F_w = rho * u * dy

F_n = rho * v * dx
F_s = rho * v * dx

println("\nFACE MASS FLUXES")

println("F_e = ", F_e)
println("F_w = ", F_w)
println("F_n = ", F_n)
println("F_s = ", F_s)


# ============================================================
# 5. FACE DIFFUSION COEFFICIENTS
# ============================================================

D_e = gamma * dy / dx
D_w = gamma * dy / dx

D_n = gamma * dx / dy
D_s = gamma * dx / dy

println("\nFACE DIFFUSION COEFFICIENTS")

println("D_e = ", D_e)
println("D_w = ", D_w)
println("D_n = ", D_n)
println("D_s = ", D_s)


# ============================================================
# 6. INITIALIZE COEFFICIENT MATRIX AND SOURCE VECTOR
# ============================================================

N = nx * ny

A = zeros(N, N)
b = zeros(N)

println("\nMATRIX SIZE = ", size(A))


# ============================================================
# 7. COEFFICIENT MATRIX ASSEMBLY
# ============================================================

for j in 1:ny

    for i in 1:nx

        # ----------------------------------------------------
        # STEP 1: CONVERT 2D INDEX INTO 1D MATRIX INDEX
        # ----------------------------------------------------

        k = (j - 1) * nx + i


        # ----------------------------------------------------
        # STEP 2: INITIALIZE COEFFICIENTS
        # ----------------------------------------------------

        aE = 0.0
        aW = 0.0
        aN = 0.0
        aS = 0.0
        aP = 0.0


        # ----------------------------------------------------
        # STEP 3: WEST FACE
        # ----------------------------------------------------

        if i > 1

            # Internal west neighbour

            aW = D_w + F_w

            A[k, k-1] = -aW

            aP += D_w

        else

            # West boundary: phi = phi_left

            aP += 2 * D_w

            b[k] += (F_w + 2 * D_w) * phi_left

        end


        # ----------------------------------------------------
        # STEP 4: EAST FACE
        # ----------------------------------------------------

        if i < nx

            # Internal east neighbour

            aE = D_e

            A[k, k+1] = -aE

            aP += D_e

        else

            # East boundary: phi = phi_right

            aP += 2 * D_e

            b[k] += 2 * D_e * phi_right

        end


        # ----------------------------------------------------
        # STEP 5: SOUTH FACE
        # ----------------------------------------------------

        if j > 1

            # Internal south neighbour

            aS = D_s + F_s

            A[k, k-nx] = -aS

            aP += D_s

        else

            # South boundary: phi = phi_bottom

            aP += 2 * D_s

            b[k] += (F_s + 2 * D_s) * phi_bottom

        end


        # ----------------------------------------------------
        # STEP 6: NORTH FACE
        # ----------------------------------------------------

        if j < ny

            # Internal north neighbour

            aN = D_n

            A[k, k+nx] = -aN

            aP += D_n

        else

            # North boundary: phi = phi_top

            aP += 2 * D_n

            b[k] += 2 * D_n * phi_top

        end


        # ----------------------------------------------------
        # STEP 7: CENTRAL COEFFICIENT
        # ----------------------------------------------------

        aP += F_e + F_n

        A[k, k] = aP


        # ----------------------------------------------------
        # STEP 8: DISPLAY COEFFICIENTS
        # ----------------------------------------------------

        println("\n------------------------------------")

        println("Control Volume: i = ", i, ", j = ", j)

        println("Matrix index k = ", k)

        println("aW = ", aW)
        println("aE = ", aE)
        println("aS = ", aS)
        println("aN = ", aN)
        println("aP = ", aP)

        println("b[k] = ", b[k])

    end

end


# ============================================================
# 8. DISPLAY MATRIX AND SOURCE VECTOR
# ============================================================

println("\nCOEFFICIENT MATRIX A")

display(A)

println("\nSOURCE VECTOR b")

display(b)


# ============================================================
# 9. SOLVE LINEAR SYSTEM
# ============================================================

phi = A \ b

println("\nSOLUTION VECTOR")

display(phi)


# ============================================================
# 10. SOLUTION VERIFICATION
# ============================================================

println("\nSOLUTION VERIFICATION")

println("A * phi = b : ", isapprox(A * phi, b))

println("Minimum phi = ", minimum(phi))

println("Maximum phi = ", maximum(phi))


# ============================================================
# 11. RESHAPE SOLUTION INTO 2D GRID
# ============================================================

phi2d = reshape(phi, nx, ny)'

println("\n2D SOLUTION MATRIX")

display(phi2d)


# ============================================================
# 12. GENERATE COORDINATE MATRICES
# ============================================================

X = repeat(reshape(xc, 1, nx), ny, 1)

Y = repeat(reshape(yc, ny, 1), 1, nx)


# ============================================================
# 13. EXPORT CSV FILES
# ============================================================

data = hcat(vec(X), vec(Y), vec(phi2d))

# Export coordinates and solution

writedlm(
    "temperature.csv",
    vcat(["x" "y" "phi"], data),
    ','
)

# Export 2D solution matrix

writedlm(
    "temperature_grid.csv",
    phi2d,
    ','
)

println("\nCSV FILES GENERATED SUCCESSFULLY")


# ============================================================
# 14. PLOT CONTOUR
# ============================================================

p = contourf(
    xc,
    yc,
    phi2d,
    levels=20,
    colorbar=true,
    xlabel="x",
    ylabel="y",
    title="2D Convection-Diffusion - First Order Upwind"
)

display(p)


# ============================================================
# 15. COMPLETION MESSAGE
# ============================================================

println("\n====================================")

println("CFD SIMULATION COMPLETED")

println("====================================")
