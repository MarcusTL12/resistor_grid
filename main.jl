using LinearAlgebra
using LinearMaps
using IterativeSolvers

# out_ij = u_ij - 0.25 * (u_i-1,j + u_i+1,j + u_i,j-1, u_i,j+1)
@inbounds function do_lap_conv!(out, u, c4, c3, c2)
    @assert size(u) == size(out)

    for j in 2:(size(u, 2)-1), i in 2:(size(u, 1)-1)
        out[i, j] = u[i, j] - c4 * (
            u[i-1, j] +
            u[i+1, j] +
            u[i, j-1] +
            u[i, j+1]
        )
    end

    for i in 2:(size(u, 1)-1)
        out[i, 1] = u[i, 1] - c3 * (
            u[i-1, 1] +
            u[i+1, 1] +
            u[i, 2]
        )

        out[i, end] = u[i, end] - c3 * (
            u[i-1, end] +
            u[i+1, end] +
            u[i, end-1]
        )
    end

    for j in 2:(size(u, 2)-1)
        out[1, j] = u[1, j] - c3 * (
            u[1, j-1] +
            u[1, j+1] +
            u[2, j]
        )

        out[end, j] = u[end, j] - c3 * (
            u[end, j-1] +
            u[end, j+1] +
            u[end-1, j]
        )
    end

    out[1, 1] = u[1, 1] - c2 * (u[1, 2] + u[2, 1])
    out[end, 1] = u[end, 1] - c2 * (u[end, 2] + u[end-1, 1])
    out[1, end] = u[1, end] - c2 * (u[1, end-1] + u[2, end])
    out[end, end] = u[end, end] - c2 * (u[end, end-1] + u[end-1, end])
end

function do_transformation!(out, u, c4, c3, c2, fixed_points)
    do_lap_conv!(out, u, c4, c3, c2)

    for (i, j) in fixed_points
        out[i, j] = u[i, j]
    end

    out
end

function make_transformation(m, n, c4, c3, c2, fixed_points)
    LinearMap(m * n; ismutating=true) do out, u
        u_grid = reshape(u, (m, n))
        out_grid = reshape(out, (m, n))

        do_transformation!(out_grid, u_grid, c4, c3, c2, fixed_points)

        out
    end
end
