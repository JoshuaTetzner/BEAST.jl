struct GPUBlockSpaceData{S,E,H,Q,V,T}
    space::S
    elements::E
    host_elements::H  # for the touching element pairs of a block
    quadrule::Q
    shapes::V
    num_shapes::Int
    coefficient_type::Type{T}
end

struct GPUBlockAssembler{O,X,Y,TX,TY,Q,R,F,D}
    operator::O
    test_space::X
    trial_space::Y
    test_data::TX
    trial_data::TY
    quadstrat::Q
    singular_rules::R
    refinement::F  # children of all trial elements if the test mesh refines them
    device::D
    gpu_blocksize::Int
end

# Batched projection builds its own local coefficient tables. Preparing the
# full sparse assembly matrix here would allocate and upload unused data.
_gpu_block_elements(space) = [chart(geometry(space), face) for face in geometry(space)]

function GPUBlockSpaceData(space::Space, quadrule, ::Type{T};
    elements=_gpu_block_elements(space), device_elements=nothing) where T

    elements_d = device_elements === nothing ? CuArray(elements) : device_elements
    quadrule_d = gpu_triangle_rule(quadrule, coordtype(first(elements)))
    shape_type = gpu_shape_type(space, elements)
    shapes_d = CuArray{shape_type}(undef, length(elements), length(quadrule_d))
    launch_gpu_kernel!(gpu_shapefunction_eval!, shapes_d, elements_d,
        refspace(space), quadrule_d; gpu_blocksize=(64, 4),
        problem_size=(length(elements), length(quadrule_d)))
    num_shapes = numfunctions(refspace(space), domain(first(elements)))
    return GPUBlockSpaceData(
        space, elements_d, elements, quadrule_d, shapes_d, num_shapes, T)
end

function block_assemblydata_gpu(data::GPUBlockSpaceData, ids, element_ids)
    element_map = Dict(element_id => i for (i, element_id) in enumerate(element_ids))
    rows = Int[]
    cols = Int[]
    values = data.coefficient_type[]

    for (block_dof, dof) in enumerate(ids)
        for shape in BEAST.basisfunction(data.space, dof)
            element = element_map[shape.cellid]
            push!(rows, block_dof)
            push!(cols, data.num_shapes * (element - 1) + shape.refid)
            push!(values, data.coefficient_type(shape.coeff))
        end
    end

    assembly_data = sparse(rows, cols, values,
        length(ids), data.num_shapes * length(element_ids))
    return CuSparseMatrixCSC(assembly_data)
end

function active_block_data(data::GPUBlockSpaceData, ids)
    element_ids = BEAST.active_element_ids(data.space, ids)
    element_ids_d = CuArray(element_ids)
    elements = data.elements[element_ids_d]
    shapes = data.shapes[element_ids_d, :]
    assembly_data = block_assemblydata_gpu(data, ids, element_ids)

    return elements, assembly_data, data.quadrule, shapes, element_ids
end

function gpu_blockassembler(operator::IntegralOperator,
    test_space::Space, trial_space::Space;
    quadstrat=BEAST.defaultquadstrat,
    gpu_blocksize=256,
    device=CUDA.device(),
    test_elements=_gpu_block_elements(test_space),
    trial_elements=test_space === trial_space ? test_elements : _gpu_block_elements(trial_space))

    strategy = resolve_gpu_quadstrat(
        quadstrat, operator, test_space, trial_space)
    CUDA.device!(device)
    T = scalartype(operator, test_space, trial_space)
    test_data = GPUBlockSpaceData(test_space, strategy.outer_rule, T; elements=test_elements)
    trial_data = test_space === trial_space && strategy.outer_rule == strategy.inner_rule ? test_data :
        GPUBlockSpaceData(trial_space, strategy.inner_rule, T;
            elements=trial_elements,
            device_elements=test_space === trial_space ? test_data.elements : nothing)

    singular_rules = nothing
    if strategy isa BEAST.DoubleNumSauterQstrat
        coordinate_type = coordtype(eltype(test_data.elements))
        singular_rules = gpu_sauterschwab_rules(strategy, coordinate_type)
    end

    refinement = nothing
    if CompScienceMeshes.refines(geometry(test_space), geometry(trial_space))
        refinement = gpu_refinement_data(test_space, trial_space,
            trial_data.host_elements, eachindex(trial_data.host_elements),
            trial_data.quadrule, gpu_shape_type(trial_space, trial_data.host_elements))
    end

    return GPUBlockAssembler(operator, test_space, trial_space, test_data,
        trial_data, strategy, singular_rules, refinement, device, gpu_blocksize)
end

# Child data of the trial elements `element_ids` of a block, in their order.
function block_refinement(refinement, element_ids)
    (; child_elements, child_shapes, child_restrictions, num_children,
        host_child_elements) = refinement
    children = vec([num_children * (element - 1) + child
        for child in 1:num_children, element in element_ids])
    children_d = CuArray(children)
    return (; child_elements=child_elements[children_d],
        child_shapes=child_shapes[children_d, :],
        child_restrictions=child_restrictions[children_d], num_children,
        host_child_elements=host_child_elements[children])
end

function (assembler::GPUBlockAssembler)(block, test_ids, trial_ids)
    size(block) == (length(test_ids), length(trial_ids)) ||
        throw(DimensionMismatch("destination size does not match block indices"))

    if isempty(test_ids) || isempty(trial_ids)
        fill!(block, zero(eltype(block)))
        return block
    end

    CUDA.device!(assembler.device)
    test_ids = collect(Int, test_ids)
    trial_ids = collect(Int, trial_ids)
    test_elements, test_assembly, test_quadrule, test_shapes, test_element_ids =
        active_block_data(assembler.test_data, test_ids)
    trial_elements, trial_assembly, trial_quadrule, trial_shapes, trial_element_ids =
        active_block_data(assembler.trial_data, trial_ids)

    touching_pairs = nothing
    refinement = isnothing(assembler.refinement) ? nothing :
        block_refinement(assembler.refinement, trial_element_ids)
    if !isnothing(assembler.singular_rules) || !isnothing(refinement)
        test_hosts = assembler.test_data.host_elements[test_element_ids]
        trial_hosts = assembler.trial_data.host_elements[trial_element_ids]
        pairs = only(gpu_touching_pairs(
            test_hosts, [eachindex(test_hosts)], trial_hosts, [eachindex(trial_hosts)]))
        touching_pairs = isnothing(refinement) ? map(CuArray, pairs) :
            gpu_child_items(reduce(vcat, pairs), length(test_hosts), test_hosts,
                refinement.host_child_elements, refinement.num_children,
                !isnothing(assembler.singular_rules))
    end

    matrix = assemblechunk_body_gpu_device!(assembler.operator,
        refspace(assembler.test_space),
        test_elements, test_assembly, test_quadrule, test_shapes,
        refspace(assembler.trial_space),
        trial_elements, trial_assembly, trial_quadrule, trial_shapes,
        assembler.quadstrat;
        gpu_blocksize=assembler.gpu_blocksize,
        singular_rules=assembler.singular_rules, refinement, touching_pairs)
    copyto!(block, matrix)

    return block
end
