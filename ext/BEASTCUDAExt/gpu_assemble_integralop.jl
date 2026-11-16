function l2g_maps!(assembly_data, nfunctions)
    active_dofs = falses(nfunctions)
    for index in CartesianIndices(assembly_data.data)
        dof = assembly_data.data[index][1]
        dof > 0 && (active_dofs[dof] = true)
    end

    local_to_global = findall(active_dofs)
    global_to_local = zeros(Int, nfunctions)
    for (local_dof, global_dof) in enumerate(local_to_global)
        global_to_local[global_dof] = local_dof
    end

    for index in CartesianIndices(assembly_data.data)
        dof, coefficient = assembly_data.data[index]
        if dof > 0
            assembly_data.data[index] = (global_to_local[dof], coefficient)
        end
    end

    return local_to_global
end

function load_assemblydata_gpu(functions::Space, elements, assembly_data,
    ::Type{T}) where T
    element_domain = domain(first(elements))
    num_shapes = numfunctions(refspace(functions), element_domain)

    local_to_global = l2g_maps!(assembly_data, numfunctions(functions))

    rows = Int[]
    cols = Int[]
    values = T[]
    for index in CartesianIndices(assembly_data.data)
        contribution, shape, element = Tuple(index)
        dof, coefficient = assembly_data.data[contribution, shape, element]
        if dof > 0
            push!(rows, dof)
            push!(cols, num_shapes * (element - 1) + shape)
            push!(values, T(coefficient))
        end
    end

    assembly_matrix = sparse(
        rows, cols, values, length(local_to_global), num_shapes * length(elements))

    return CuArray(elements), CuSparseMatrixCSC(assembly_matrix),
        local_to_global, element_domain, coordtype(first(elements))
end

function gpu_triangle_rule(order, ::Type{T}) where T
    points, weights = CompScienceMeshes.trgauss(order)
    rule = Vector{Tuple{SVector{2,T},T}}(undef, length(weights))
    for i in eachindex(weights)
        point = SVector{2,T}(points[1,i], points[2,i])
        rule[i] = (point, T(weights[i]))
    end
    return CuArray(rule)
end

function gpu_sauterschwab_rules(strategy, coordinate_type)
    return (
        CommonVertex(CuArray(BEAST._sauterschwab_legendre_rule(
            strategy.sauter_schwab_common_vert, coordinate_type))),
        CommonEdge(CuArray(BEAST._sauterschwab_legendre_rule(
            strategy.sauter_schwab_common_edge, coordinate_type))),
        CommonFace(CuArray(BEAST._sauterschwab_legendre_rule(
            strategy.sauter_schwab_common_face, coordinate_type))),
    )
end

function gpu_shapefunction_eval!(shape_values, elements, local_space, quadrule)
    element_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    quadrature_index = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if element_index <= length(elements) && quadrature_index <= length(quadrule)
        element = elements[element_index]
        point = quadrule[quadrature_index][1]
        shape_values[element_index, quadrature_index] =
            local_space(neighborhood(element, point))
    end

    return nothing
end

# Neighborhood with only what the double-numerical integrands read, the point
# and the normal, instead of a `MeshPointNM`, which carries the whole simplex
# through every quadrature iteration and raises the register pressure of the
# kernels. The integrands of the GPU-supported operators only call `cartesian`
# and `normal`; Sauter-Schwab integration builds its own neighborhoods.
struct GPUNeighborhood{U,S}
    cartesian::SVector{U,S}
    normal::SVector{U,S}
end
CompScienceMeshes.cartesian(x::GPUNeighborhood) = x.cartesian
CompScienceMeshes.normal(x::GPUNeighborhood) = x.normal

@inline function gpu_doublenum_integral(integrand,
    test_element, trial_element, test_values, trial_values,
    test_local_space, trial_local_space, test_quadrule, trial_quadrule,
    ::Type{T}) where T

    num_test_shapes = numfunctions(test_local_space, domain(test_element))
    num_trial_shapes = numfunctions(trial_local_space, domain(trial_element))
    z = zeros(SMatrix{num_test_shapes,num_trial_shapes,T})

    # Jacobian and normal are constant on flat elements.
    test_jacobian = jacobian(neighborhood(test_element, test_quadrule[1][1]))
    trial_jacobian = jacobian(neighborhood(trial_element, trial_quadrule[1][1]))
    test_normal = test_element.normals[1]
    trial_normal = trial_element.normals[1]

    for test_quadrature_index in eachindex(test_quadrule)
        test_point, test_weight = test_quadrule[test_quadrature_index]
        x = GPUNeighborhood(barytocart(test_element, test_point), test_normal)
        weighted_test_jacobian = test_weight * test_jacobian

        for trial_quadrature_index in eachindex(trial_quadrule)
            trial_point, trial_weight = trial_quadrule[trial_quadrature_index]
            y = GPUNeighborhood(barytocart(trial_element, trial_point), trial_normal)
            weight = weighted_test_jacobian * trial_weight * trial_jacobian
            z += weight * integrand(x, y,
                test_values[test_quadrature_index],
                trial_values[trial_quadrature_index])
        end
    end

    return z
end

function gpu_momintegral_doublenum_pair!(zlocal, operator, pair,
    test_elements, trial_elements, test_shapes, trial_shapes,
    test_local_space, trial_local_space, test_quadrule, trial_quadrule)

    num_test_elements = length(test_elements)
    test_index = mod(pair - 1, num_test_elements) + 1
    trial_index = div(pair - 1, num_test_elements) + 1

    test_element = test_elements[test_index]
    trial_element = trial_elements[trial_index]
    num_test_shapes = numfunctions(test_local_space, domain(test_element))
    num_trial_shapes = numfunctions(trial_local_space, domain(trial_element))

    integrand = BEAST.Integrand(operator, test_local_space, trial_local_space,
        test_element, trial_element)

    z = gpu_doublenum_integral(integrand,
        test_element, trial_element,
        view(test_shapes, test_index, :), view(trial_shapes, trial_index, :),
        test_local_space, trial_local_space, test_quadrule, trial_quadrule,
        eltype(zlocal))

    test_offset = num_test_shapes * (test_index - 1)
    trial_offset = num_trial_shapes * (trial_index - 1)
    for trial_shape in 1:num_trial_shapes
        for test_shape in 1:num_test_shapes
            zlocal[test_offset + test_shape, trial_offset + trial_shape] =
                z[test_shape, trial_shape]
        end
    end

    return nothing
end

function gpu_momintegral_doublenum_allpairs!(zlocal, operator,
    test_elements, trial_elements, test_shapes, trial_shapes,
    test_local_space, trial_local_space, test_quadrule, trial_quadrule)

    pair = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if pair <= length(test_elements) * length(trial_elements)
        gpu_momintegral_doublenum_pair!(zlocal, operator, pair,
            test_elements, trial_elements, test_shapes, trial_shapes,
            test_local_space, trial_local_space, test_quadrule, trial_quadrule)
    end

    return nothing
end

@inline function gpu_sauterschwab_reorder(
    test_vertices, trial_vertices, strategy)

    I = MVector{3,Int}(undef)
    J = MVector{3,Int}(undef)
    K = MVector{3,Int}(undef)
    L = MVector{3,Int}(undef)
    SauterSchwabQuadrature.reorder!(
        I, J, K, L, test_vertices, trial_vertices, strategy)

    return SVector(I), SVector(J)
end

@inline function gpu_sauterschwab_integral(integrand,
    test_element, trial_element, strategy)

    I, J = gpu_sauterschwab_reorder(
        vertices(test_element), vertices(trial_element), strategy)
    pulledback_integrand = BEAST.pulledback_integrand(
        integrand, I, test_element, J, trial_element)

    return BEAST.sauterschwab_parameterized(pulledback_integrand, strategy)
end

function gpu_momintegral_sauterschwab!(zlocal, operator, num_pairs, pairs,
    test_elements, trial_elements, test_local_space, trial_local_space, strategy)

    pair_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if pair_index <= num_pairs
        num_test_elements = length(test_elements)
        pair = pairs[pair_index]
        test_index = mod(pair - 1, num_test_elements) + 1
        trial_index = div(pair - 1, num_test_elements) + 1

        test_element = test_elements[test_index]
        trial_element = trial_elements[trial_index]
        num_test_shapes = numfunctions(test_local_space, domain(test_element))
        num_trial_shapes = numfunctions(trial_local_space, domain(trial_element))

        integrand = BEAST.Integrand(operator, test_local_space, trial_local_space,
            test_element, trial_element)
        z = gpu_sauterschwab_integral(integrand,
            test_element, trial_element, strategy)

        test_offset = num_test_shapes * (test_index - 1)
        trial_offset = num_trial_shapes * (trial_index - 1)
        for trial_shape in 1:num_trial_shapes
            for test_shape in 1:num_test_shapes
                zlocal[test_offset + test_shape, trial_offset + trial_shape] =
                    z[test_shape, trial_shape]
            end
        end
    end

    return nothing
end

# A test mesh refining the trial mesh, as `BEAST.TestRefinesTrialQRule`: a
# touching pair is integrated against every child of the trial element, with
# the rule the conforming strategy picks for that child pair, and the child
# shapes are mapped back to the trial shapes by the restriction `Q` of the
# child, `z[i,j] += zchild[i,k] Q[j,k]`. The (pair, child) items are classified
# on the host, so every rule runs in its own launch.

# Children of the trial elements `tile` in the refined test mesh, the trial
# shapes on them and their restrictions. The children of trial element `e` of
# the tile are entries `num_children * (e - 1) .+ (1:num_children)`.
function gpu_refinement_data(test_functions, trial_functions, trial_elements,
    tile, quadrule, shape_type)

    test_mesh = geometry(test_functions)
    parent_mesh = CompScienceMeshes.parent(test_mesh)
    local_space = refspace(trial_functions)
    elements = trial_elements[tile]
    num_children = length(CompScienceMeshes.children(parent_mesh, first(tile)))
    num_shapes = numfunctions(local_space, domain(first(elements)))
    C = coordtype(first(elements))

    host_child_elements = Vector{eltype(elements)}(undef, num_children * length(tile))
    restrictions = Vector{SMatrix{num_shapes,num_shapes,C,num_shapes^2}}(
        undef, num_children * length(tile))
    Q = zeros(C, num_shapes, num_shapes)
    for (element, cell) in enumerate(tile)
        parent_chart = elements[element]
        children = CompScienceMeshes.children(parent_mesh, cell)
        length(children) == num_children || throw(ArgumentError(
            "GPU assembly requires the same number of children per trial element"))
        for (k, child) in enumerate(children)
            child_chart = chart(test_mesh, child)
            overlap = simplex(map(v -> carttobary(parent_chart, v),
                child_chart.vertices))
            BEAST.restrict!(Q, local_space, parent_chart, child_chart, overlap)
            index = num_children * (element - 1) + k
            host_child_elements[index] = child_chart
            restrictions[index] = SMatrix{num_shapes,num_shapes,C}(Q)
        end
    end

    child_elements = CuArray(host_child_elements)
    child_shapes = CuArray{shape_type}(
        undef, length(child_elements), length(quadrule))
    launch_gpu_kernel!(gpu_shapefunction_eval!,
        child_shapes, child_elements, local_space, quadrule;
        gpu_blocksize=(64, 4),
        problem_size=(length(child_elements), length(quadrule)))

    return (; child_elements, child_shapes,
        child_restrictions=CuArray(restrictions), num_children, host_child_elements)
end

# The (pair, child) items of the touching `pairs`, with the test element
# `test_indices[p]` and trial element `trial_indices[p]` of pair `p`: item
# `num_children * (p - 1) + k` is child `k`. `classes[hits + 1]` lists the items
# by vertices shared with their child, all double-numerical unless `singular`.
function gpu_child_items(pairs, test_indices, trial_indices, test_hosts,
    host_child_elements, num_children, singular)

    num_items = num_children * length(pairs)
    item_tests = Vector{Int}(undef, num_items)
    item_children = Vector{Int}(undef, num_items)
    classes = ntuple(_ -> Int[], 4)
    for p in eachindex(pairs)
        test, trial = test_indices[p], trial_indices[p]
        for k in 1:num_children
            item = num_children * (p - 1) + k
            child = num_children * (trial - 1) + k
            item_tests[item] = test
            item_children[item] = child
            hits = singular ?
                BEAST._numhits(test_hosts[test], host_child_elements[child]) : 0
            push!(classes[hits + 1], item)
        end
    end
    return (; pairs=CuArray(pairs), item_tests=CuArray(item_tests),
        item_children=CuArray(item_children), classes=map(CuArray, classes))
end

# Child items of touching `pairs` numbered `(trial - 1) * num_test_elements +
# test` within a tile or block.
function gpu_child_items(pairs, num_test_elements::Integer, test_hosts,
    host_child_elements, num_children, singular)

    return gpu_child_items(pairs,
        [mod(pair - 1, num_test_elements) + 1 for pair in pairs],
        [div(pair - 1, num_test_elements) + 1 for pair in pairs],
        test_hosts, host_child_elements, num_children, singular)
end

function gpu_child_doublenum!(zchild, operator, items, num_items,
    item_tests, item_children, test_elements, test_shapes,
    child_elements, child_shapes, test_local_space, trial_local_space,
    test_quadrule, trial_quadrule)

    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= num_items
        item = items[index]
        test, child = item_tests[item], item_children[item]
        test_element = test_elements[test]
        child_element = child_elements[child]
        integrand = BEAST.Integrand(operator, test_local_space,
            trial_local_space, test_element, child_element)
        zchild[item] = gpu_doublenum_integral(integrand,
            test_element, child_element,
            view(test_shapes, test, :), view(child_shapes, child, :),
            test_local_space, trial_local_space, test_quadrule, trial_quadrule,
            eltype(eltype(zchild)))
    end
    return nothing
end

function gpu_child_sauterschwab!(zchild, operator, items, num_items,
    item_tests, item_children, test_elements, child_elements,
    test_local_space, trial_local_space, strategy)

    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= num_items
        item = items[index]
        test_element = test_elements[item_tests[item]]
        child_element = child_elements[item_children[item]]
        integrand = BEAST.Integrand(operator, test_local_space,
            trial_local_space, test_element, child_element)
        zchild[item] = gpu_sauterschwab_integral(integrand,
            test_element, child_element, strategy)
    end
    return nothing
end

# Sum the children of every touching pair and write it with `store`.
function gpu_child_contract!(target, store, num_test_elements, pairs, num_pairs,
    zchild, item_children, child_restrictions, num_children)

    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= num_pairs
        z = zero(eltype(zchild))
        for k in 1:num_children
            item = num_children * (index - 1) + k
            z += zchild[item] * transpose(child_restrictions[item_children[item]])
        end
        store(target, pairs[index], num_test_elements, z)
    end
    return nothing
end

@inline function gpu_dense_store!(zlocal, pair, num_test_elements,
    z::SMatrix{M,N}) where {M,N}

    test_offset = M * mod(pair - 1, num_test_elements)
    trial_offset = N * div(pair - 1, num_test_elements)
    for trial_shape in 1:N
        for test_shape in 1:M
            zlocal[test_offset + test_shape, trial_offset + trial_shape] =
                z[test_shape, trial_shape]
        end
    end
    return nothing
end

# Overwrite the touching pairs of `items` (see `gpu_child_items`) in `target`.
function gpu_refined_overwrite!(target, store, num_test_elements, operator,
    test_elements, test_shapes, refinement, items, singular_rules,
    num_test_shapes, num_trial_shapes, test_local_space, trial_local_space,
    test_quadrule, trial_quadrule; gpu_blocksize)

    (; child_elements, child_shapes, child_restrictions, num_children) = refinement
    (; pairs, item_tests, item_children, classes) = items
    isempty(pairs) && return target

    T = eltype(target)
    zchild = CuArray{SMatrix{num_test_shapes,num_trial_shapes,T,
        num_test_shapes * num_trial_shapes}}(undef, length(item_tests))
    launch_gpu_kernel!(gpu_child_doublenum!, zchild, operator,
        classes[1], length(classes[1]), item_tests, item_children,
        test_elements, test_shapes, child_elements, child_shapes,
        test_local_space, trial_local_space, test_quadrule, trial_quadrule;
        gpu_blocksize, problem_size=length(classes[1]))
    if !isnothing(singular_rules)
        for (strategy, class) in zip(singular_rules, classes[2:4])
            launch_gpu_kernel!(gpu_child_sauterschwab!, zchild, operator,
                class, length(class), item_tests, item_children,
                test_elements, child_elements,
                test_local_space, trial_local_space, strategy;
                gpu_blocksize, problem_size=length(class))
        end
    end
    launch_gpu_kernel!(gpu_child_contract!, target, store, num_test_elements,
        pairs, length(pairs), zchild, item_children, child_restrictions,
        num_children; gpu_blocksize, problem_size=length(pairs))
    return target
end

# Touching element pairs of each test and trial tile, as tile-local pair indices
# `(trial - 1) * num_test_elements + test`, one list per number of shared
# vertices `BEAST._numhits` (common vertex, edge, face). Candidates share a
# vertex coordinate, which holds within a mesh and between a mesh and its
# refinement; each is classified with `_numhits`, as on the CPU.
function gpu_touching_pairs(test_elements, test_tiles, trial_elements, trial_tiles)
    pairs = [ntuple(_ -> Int[], 3) for _ in test_tiles, _ in trial_tiles]
    (isempty(test_elements) || isempty(trial_elements)) && return pairs

    elements_at = Dict{eltype(first(test_elements).vertices),Vector{Int}}()
    for (test, element) in enumerate(test_elements), vertex in element.vertices
        push!(get!(Vector{Int}, elements_at, vertex), test)
    end
    test_tile_of = zeros(Int, length(test_elements))
    for (tile, indices) in enumerate(test_tiles)
        test_tile_of[indices] .= tile
    end

    candidates = Int[]
    for (trial_tile, trial_indices) in enumerate(trial_tiles)
        for (trial_local, trial) in enumerate(trial_indices)
            trial_element = trial_elements[trial]
            empty!(candidates)
            for vertex in trial_element.vertices
                append!(candidates, get(elements_at, vertex, Int[]))
            end
            for test in unique!(sort!(candidates))
                hits = BEAST._numhits(test_elements[test], trial_element)
                hits > 0 || continue
                test_tile = test_tile_of[test]
                test_local = test - first(test_tiles[test_tile]) + 1
                push!(pairs[test_tile, trial_tile][hits],
                    (trial_local - 1) * length(test_tiles[test_tile]) + test_local)
            end
        end
    end
    return pairs
end

function build_matrix!(matrix, zlocal, test_assembly, trial_assembly)
    T = promote_type(eltype(zlocal), eltype(trial_assembly))
    trial_projection = CuArray{T}(
        undef, size(trial_assembly, 1), size(zlocal, 1))

    CUSPARSE.mm!('N', 'T', one(T), trial_assembly, zlocal,
        zero(T), trial_projection, 'O')
    CUSPARSE.mm!('N', 'T', one(eltype(matrix)), test_assembly, trial_projection,
        zero(eltype(matrix)), matrix, 'O')

    return nothing
end

function assemble_primer_gpu(functions::Space, quadrule, ::Type{T}) where T
    elements, assembly_data, _ = BEAST.assemblydata(functions)
    return assemble_primer_gpu(
        functions, elements, assembly_data, quadrule, T)
end

function gpu_shape_type(functions::Space, elements)
    T = coordtype(first(elements))
    point = SVector{2,T}(one(T) / 3, one(T) / 3)
    return typeof(refspace(functions)(neighborhood(first(elements), point)))
end

function assemble_primer_gpu(functions::Space, elements, assembly_data,
    quadrule, ::Type{T},
    shape_type=gpu_shape_type(functions, elements)) where T

    elements, assembly_data, local_to_global, _, coordinate_type =
        load_assemblydata_gpu(functions, elements, assembly_data, T)
    local_space = refspace(functions)

    quadrule_d = gpu_triangle_rule(quadrule, coordinate_type)
    shape_values = CuArray{shape_type}(
        undef, length(elements), length(quadrule_d))

    launch_gpu_kernel!(gpu_shapefunction_eval!,
        shape_values, elements, local_space, quadrule_d;
        gpu_blocksize=(64, 4), problem_size=(length(elements), length(quadrule_d)))

    return local_to_global, (elements, assembly_data), (quadrule_d, shape_values)
end

# All element pairs are integrated double-numerically; the few touching pairs
# are then integrated again and overwrite their entries. `touching_pairs` holds
# the pairs by number of shared vertices for Sauter-Schwab on conforming
# meshes, or the child items (see `gpu_child_items`) if the test mesh refines
# the trial mesh (`refinement`).
function gpu_zlocal_doublenum(operator,
    test_local_space, test_elements, test_assembly, test_quadrule, test_shapes,
    trial_local_space, trial_elements, trial_assembly, trial_quadrule, trial_shapes;
    gpu_blocksize)

    num_test_shapes = div(size(test_assembly, 2), length(test_elements))
    num_trial_shapes = div(size(trial_assembly, 2), length(trial_elements))
    T = promote_type(scalartype(operator),
        eltype(test_assembly), eltype(trial_assembly))

    zlocal = CuArray{T}(undef,
        num_test_shapes * length(test_elements),
        num_trial_shapes * length(trial_elements))
    launch_gpu_kernel!(gpu_momintegral_doublenum_allpairs!, zlocal, operator,
        test_elements, trial_elements, test_shapes, trial_shapes,
        test_local_space, trial_local_space, test_quadrule, trial_quadrule;
        gpu_blocksize=gpu_blocksize,
        problem_size=length(test_elements) * length(trial_elements))

    return zlocal
end

function gpu_project_zlocal(zlocal, test_assembly, trial_assembly)
    matrix = CuArray{eltype(zlocal)}(
        undef, size(test_assembly, 1), size(trial_assembly, 1))
    build_matrix!(matrix, zlocal, test_assembly, trial_assembly)
    return matrix
end

function assemblechunk_body_gpu_device!(operator::IntegralOperator,
    test_local_space, test_elements, test_assembly, test_quadrule, test_shapes,
    trial_local_space, trial_elements, trial_assembly, trial_quadrule, trial_shapes,
    quadstrat::Union{BEAST.DoubleNumQStrat,BEAST.DoubleNumSauterQstrat};
    gpu_blocksize, singular_rules=nothing, refinement=nothing,
    touching_pairs=nothing)

    zlocal = gpu_zlocal_doublenum(operator,
        test_local_space, test_elements, test_assembly, test_quadrule, test_shapes,
        trial_local_space, trial_elements, trial_assembly, trial_quadrule, trial_shapes;
        gpu_blocksize)

    if quadstrat isa BEAST.DoubleNumSauterQstrat && isnothing(singular_rules)
        coordinate_type = coordtype(eltype(test_elements))
        singular_rules = gpu_sauterschwab_rules(quadstrat, coordinate_type)
    end
    if !isnothing(refinement)
        gpu_refined_overwrite!(zlocal, gpu_dense_store!, length(test_elements),
            operator, test_elements, test_shapes, refinement, touching_pairs,
            singular_rules,
            div(size(test_assembly, 2), length(test_elements)),
            div(size(trial_assembly, 2), length(trial_elements)),
            test_local_space, trial_local_space, test_quadrule, trial_quadrule;
            gpu_blocksize)
    elseif !isnothing(singular_rules)
        for (pairs, strategy) in zip(touching_pairs, singular_rules)
            launch_gpu_kernel!(gpu_momintegral_sauterschwab!, zlocal, operator,
                length(pairs), pairs,
                test_elements, trial_elements, test_local_space, trial_local_space,
                strategy;
                gpu_blocksize=gpu_blocksize, problem_size=length(pairs))
        end
    end

    return gpu_project_zlocal(zlocal, test_assembly, trial_assembly)
end

function assemblechunk_body_gpu!(operator::IntegralOperator,
    test_local_space, test_elements, test_assembly, test_quadrule, test_shapes,
    trial_local_space, trial_elements, trial_assembly, trial_quadrule, trial_shapes,
    quadstrat::Union{BEAST.DoubleNumQStrat,BEAST.DoubleNumSauterQstrat};
    gpu_blocksize, kwargs...)

    matrix = assemblechunk_body_gpu_device!(operator,
        test_local_space, test_elements, test_assembly, test_quadrule, test_shapes,
        trial_local_space, trial_elements, trial_assembly, trial_quadrule, trial_shapes,
        quadstrat; gpu_blocksize, kwargs...)

    return Array(matrix)
end

struct GPUDenseAssemblyData{D,X,Y,R,F,P}
    device::D
    test_data::X
    trial_data::Y
    singular_rules::R
    refinement::F  # children per trial tile if the test mesh refines the trial mesh
    touching_pairs::P  # per test and trial tile: pairs by shared vertices, or child items
end

function gpu_dense_assembly_data(device,
    test_functions, test_elements, test_assembly, test_tiles,
    trial_functions, trial_elements, trial_assembly, trial_tiles,
    quadstrat, ::Type{T}) where T

    CUDA.device!(device)
    test_shape_type = gpu_shape_type(test_functions, test_elements)
    trial_shape_type = gpu_shape_type(trial_functions, trial_elements)
    test_data = map(test_tiles) do tile
        elements = test_elements[tile]
        assembly_data = BEAST.AssemblyData(test_assembly.data[:, :, tile])
        assemble_primer_gpu(test_functions, elements, assembly_data,
            quadstrat.outer_rule, T, test_shape_type)
    end
    trial_data = map(trial_tiles) do tile
        elements = trial_elements[tile]
        assembly_data = BEAST.AssemblyData(trial_assembly.data[:, :, tile])
        assemble_primer_gpu(trial_functions, elements, assembly_data,
            quadstrat.inner_rule, T, trial_shape_type)
    end

    singular_rules = nothing
    if quadstrat isa BEAST.DoubleNumSauterQstrat
        coordinate_type = coordtype(eltype(test_elements))
        singular_rules = gpu_sauterschwab_rules(quadstrat, coordinate_type)
    end

    refinement = nothing
    if CompScienceMeshes.refines(geometry(test_functions), geometry(trial_functions))
        refinement = map(trial_tiles, trial_data) do tile, (_, _, (quadrule, _))
            gpu_refinement_data(test_functions, trial_functions, trial_elements,
                tile, quadrule, trial_shape_type)
        end
    end

    touching_pairs = nothing
    if !isnothing(singular_rules) || !isnothing(refinement)
        pairs = gpu_touching_pairs(test_elements, test_tiles, trial_elements, trial_tiles)
        touching_pairs = isnothing(refinement) ? map(lists -> map(CuArray, lists), pairs) :
            [gpu_child_items(reduce(vcat, pairs[test_tile, trial_tile]),
                length(test_tiles[test_tile]), view(test_elements, test_tiles[test_tile]),
                refinement[trial_tile].host_child_elements,
                refinement[trial_tile].num_children, !isnothing(singular_rules))
            for test_tile in eachindex(test_tiles), trial_tile in eachindex(trial_tiles)]
    end

    CUDA.synchronize()
    return GPUDenseAssemblyData(CUDA.device(), test_data, trial_data,
        singular_rules, refinement, touching_pairs)
end

function assemble_gpu!(operator::IntegralOperator,
    test_functions::Space, trial_functions::Space, store,
    quadstrat::Union{BEAST.DoubleNumQStrat,BEAST.DoubleNumSauterQstrat};
    gpu_blocksize,
    tilingstrat=nothing,
    nstreams::Int=1,
    devices=(CUDA.device(),))

    nstreams > 0 || throw(ArgumentError("number of CUDA streams must be positive"))
    devices = collect(devices)
    isempty(devices) && throw(ArgumentError("at least one CUDA device is required"))
    length(unique(devices)) == length(devices) ||
        throw(ArgumentError("CUDA devices must be unique"))
    if isnothing(tilingstrat)
        num_workers = length(devices) * nstreams
        tilingstrat = TilingStrategy(
            EqualTiling(num_workers), EqualTiling(1))
    end

    T = scalartype(operator, test_functions, trial_functions)

    test_geometry = geometry(test_functions)
    trial_geometry = geometry(trial_functions)
    test_tiles = tileindices(numcells(test_geometry), tilingstrat[1])
    trial_tiles = tileindices(numcells(trial_geometry), tilingstrat[2])

    test_elements, test_assembly, _ =
        BEAST.assemblydata(test_functions; onlyactives=false)
    trial_elements, trial_assembly, _ =
        BEAST.assemblydata(trial_functions; onlyactives=false)

    data_tasks = map(devices) do device
        Threads.@spawn gpu_dense_assembly_data(device,
            test_functions, test_elements, test_assembly, test_tiles,
            trial_functions, trial_elements, trial_assembly, trial_tiles,
            quadstrat, T)
    end
    device_data = fetch.(data_tasks)

    num_test_tiles = length(test_tiles)
    num_trial_tiles = length(trial_tiles)
    num_tile_pairs = num_test_tiles * num_trial_tiles
    num_workers = min(length(device_data) * nstreams, num_tile_pairs)

    result_type = Tuple{Matrix{T},Vector{Int},Vector{Int}}
    results = Channel{result_type}(2 * num_workers)
    producer = Threads.@spawn begin
        try
            @sync for worker in 1:num_workers
                Threads.@spawn let worker=worker
                    data = device_data[mod(worker - 1, length(device_data)) + 1]
                    CUDA.device!(data.device)
                    for tile_pair in worker:num_workers:num_tile_pairs
                        test_tile = mod(tile_pair - 1, num_test_tiles) + 1
                        trial_tile = div(tile_pair - 1, num_test_tiles) + 1

                        test_local_to_global,
                            (test_tile_elements, test_tile_assembly),
                            (test_quadrule, test_shapes) = data.test_data[test_tile]
                        trial_local_to_global,
                            (trial_tile_elements, trial_tile_assembly),
                            (trial_quadrule, trial_shapes) = data.trial_data[trial_tile]

                        matrix = assemblechunk_body_gpu!(operator,
                            refspace(test_functions),
                            test_tile_elements, test_tile_assembly,
                            test_quadrule, test_shapes,
                            refspace(trial_functions),
                            trial_tile_elements, trial_tile_assembly,
                            trial_quadrule, trial_shapes, quadstrat;
                            gpu_blocksize, singular_rules=data.singular_rules,
                            refinement=isnothing(data.refinement) ? nothing :
                                data.refinement[trial_tile],
                            touching_pairs=isnothing(data.touching_pairs) ? nothing :
                                data.touching_pairs[test_tile, trial_tile])

                        put!(results,
                            (matrix, test_local_to_global, trial_local_to_global))
                    end
                end
            end
        finally
            close(results)
        end
    end

    for (matrix, test_local_to_global, trial_local_to_global) in results
        for trial_dof in axes(matrix, 2)
            for test_dof in axes(matrix, 1)
                store(matrix[test_dof, trial_dof],
                    test_local_to_global[test_dof], trial_local_to_global[trial_dof])
            end
        end
    end
    fetch(producer)

    return nothing
end

function assemble_gpu!(operator::IntegralOperator,
    test_functions::Space, trial_functions::Space, store, quadstrat;
    kwargs...)

    throw(ArgumentError(
        "GPU assembly currently supports DoubleNumQStrat and DoubleNumSauterQstrat, got $(typeof(quadstrat))"))
end

function assemble!(operator::IntegralOperator,
    test_functions::Space, trial_functions::Space, store,
    threading::Type{Threading{:gpu}};
    quadstrat=BEAST.defaultquadstrat,
    gpu_blocksize=256,
    tilingstrat=nothing,
    nstreams::Int=1,
    devices=(CUDA.device(),),
    kwargs...)

    numfunctions(test_functions) == 0 && return
    numfunctions(trial_functions) == 0 && return

    strategy = resolve_gpu_quadstrat(
        quadstrat, operator, test_functions, trial_functions)
    return assemble_gpu!(operator, test_functions, trial_functions, store, strategy;
        gpu_blocksize, tilingstrat, nstreams, devices)
end
