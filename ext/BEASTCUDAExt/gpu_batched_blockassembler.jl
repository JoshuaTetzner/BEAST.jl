using BEAST.OhMyThreads: @tasks, @set, DynamicScheduler, SerialScheduler, tmap

@inline function locate_batched_block(index, offsets, num_blocks)
    lower = 1
    upper = num_blocks
    while lower < upper
        middle = (lower + upper + 1) >>> 1
        if offsets[middle] < index
            lower = middle
        else
            upper = middle - 1
        end
    end
    return lower
end

# Global test and trial element of the batched `pair`.
@inline function batched_pair_elements(pair, pair_offsets, test_offsets,
    trial_offsets, test_elements, trial_elements, num_blocks)

    block = locate_batched_block(pair, pair_offsets, num_blocks)
    local_pair = pair - pair_offsets[block] - 1
    num_test_elements = test_offsets[block + 1] - test_offsets[block]
    test_local = mod(local_pair, num_test_elements)
    trial_local = div(local_pair, num_test_elements)
    return test_elements[test_offsets[block] + test_local + 1],
        trial_elements[trial_offsets[block] + trial_local + 1]
end

@inline function batched_store!(zstage, pair, z::SMatrix{M,N}) where {M,N}
    offset = (pair - 1) * M * N
    for trial_shape in 1:N
        for test_shape in 1:M
            zstage[offset + (trial_shape - 1) * M + test_shape] =
                z[test_shape, trial_shape]
        end
    end
    return nothing
end

# Every pair of the chunk, double-numerically.
function gpu_batched_integrate_far!(zstage, operator, total_pairs,
    pair_offsets, test_offsets, trial_offsets,
    test_elements, trial_elements, num_blocks,
    all_test_elements::CuDeviceVector{S}, all_trial_elements,
    test_shapes, trial_shapes, test_local_space, trial_local_space,
    test_quadrule, trial_quadrule) where S

    pair = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if pair <= total_pairs
        test_index, trial_index = batched_pair_elements(pair, pair_offsets,
            test_offsets, trial_offsets, test_elements, trial_elements, num_blocks)
        test_element = all_test_elements[test_index]
        trial_element = all_trial_elements[trial_index]
        integrand = BEAST.Integrand(operator,
            test_local_space, trial_local_space, test_element, trial_element)
        z = gpu_doublenum_integral(integrand,
            test_element, trial_element,
            view(test_shapes, test_index, :),
            view(trial_shapes, trial_index, :),
            test_local_space, trial_local_space, test_quadrule, trial_quadrule,
            eltype(zstage))
        batched_store!(zstage, pair, z)
    end

    return nothing
end

# Number of shared vertices (`BEAST._numhits`) of every pair of the chunk.
function gpu_batched_classify!(labels, total_pairs,
    pair_offsets, test_offsets, trial_offsets,
    test_elements, trial_elements, num_blocks,
    all_test_elements, all_trial_elements)

    pair = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if pair <= total_pairs
        test_index, trial_index = batched_pair_elements(pair, pair_offsets,
            test_offsets, trial_offsets, test_elements, trial_elements, num_blocks)
        labels[pair] = UInt8(BEAST._numhits(
            all_test_elements[test_index], all_trial_elements[trial_index]))
    end

    return nothing
end

# Touching pairs `touching[positions]` with one Sauter-Schwab `strategy`,
# stored at their position in the touching list.
function gpu_batched_integrate_sauterschwab!(ztouch, operator,
    positions, num_pairs, test_indices, trial_indices,
    all_test_elements::CuDeviceVector{S}, all_trial_elements,
    test_local_space, trial_local_space, strategy) where S

    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= num_pairs
        position = positions[index]
        test_element = all_test_elements[test_indices[position]]
        trial_element = all_trial_elements[trial_indices[position]]
        integrand = BEAST.Integrand(operator,
            test_local_space, trial_local_space, test_element, trial_element)
        z = gpu_sauterschwab_integral(integrand,
            test_element, trial_element, strategy)
        batched_store!(ztouch, position, z)
    end

    return nothing
end

@inline gpu_batched_child_store!(zstage, pair, _, z) = batched_store!(zstage, pair, z)

# Overwrite the touching pairs `pairs` of a chunk with their integrals at
# `positions` of the touching list.
function gpu_batched_touching_gather!(zstage, pairs, positions, num_pairs,
    ztouch, num_entries)

    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= num_pairs
        target = (pairs[index] - 1) * num_entries
        source = (positions[index] - 1) * num_entries
        for entry in 1:num_entries
            zstage[target + entry] = ztouch[source + entry]
        end
    end

    return nothing
end

function gpu_batched_project!(output, total_cells,
    cell_offsets, row_offsets, column_offsets,
    pair_offsets, test_offsets, num_blocks, num_test_shapes, num_trial_shapes,
    row_entry_offsets, row_entry_elements, row_entry_shapes, row_entry_coefficients,
    column_entry_offsets, column_entry_elements, column_entry_shapes,
    column_entry_coefficients, zstage::CuDeviceVector{T}) where T

    cell = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if cell <= total_cells
        block = locate_batched_block(cell, cell_offsets, num_blocks)
        local_cell = cell - cell_offsets[block] - 1
        num_rows = row_offsets[block + 1] - row_offsets[block]
        local_row = mod(local_cell, num_rows)
        local_column = div(local_cell, num_rows)
        row = row_offsets[block] + local_row + 1
        column = column_offsets[block] + local_column + 1
        num_test_elements = test_offsets[block + 1] - test_offsets[block]

        value = zero(T)
        for row_entry in
            (row_entry_offsets[row] + 1):row_entry_offsets[row + 1]
            test_local = row_entry_elements[row_entry]
            test_shape = row_entry_shapes[row_entry]
            test_coefficient = row_entry_coefficients[row_entry]

            for column_entry in
                (column_entry_offsets[column] + 1):column_entry_offsets[column + 1]
                trial_local = column_entry_elements[column_entry]
                trial_shape = column_entry_shapes[column_entry]
                trial_coefficient = column_entry_coefficients[column_entry]
                pair = pair_offsets[block] + test_local - 1 +
                    (trial_local - 1) * num_test_elements + 1
                index = (pair - 1) * num_test_shapes * num_trial_shapes +
                    (trial_shape - 1) * num_test_shapes + test_shape
                value += test_coefficient * trial_coefficient * zstage[index]
            end
        end
        output[cell_offsets[block] + local_column * num_rows + local_row + 1] = value
    end

    return nothing
end

# Limit the host workers per GPU so concurrent devices share the CPU budget.
metadata_scheduler(nblocks) = nblocks < 512 || Threads.nthreads(:default) == 1 ?
    SerialScheduler() : DynamicScheduler(; ntasks=min(8, Threads.nthreads(:default)))

function batched_entry_table(space, ids_per_block, dof_offsets,
    elements, element_offsets, ::Type{T}) where T

    num_blocks = length(ids_per_block)
    entry_offsets = zeros(Int32, dof_offsets[end] + 1)
    scheduler = metadata_scheduler(num_blocks)
    @tasks for block in 1:num_blocks
        @set scheduler = scheduler
        for (local_dof, dof) in enumerate(ids_per_block[block])
            entry_offsets[dof_offsets[block] + local_dof + 1] =
                length(BEAST.basisfunction(space, dof))
        end
    end
    cumsum!(entry_offsets, entry_offsets)

    num_entries = entry_offsets[end]
    entry_elements = Vector{Int32}(undef, num_entries)
    entry_shapes = Vector{Int32}(undef, num_entries)
    entry_coefficients = Vector{T}(undef, num_entries)

    @tasks for block in 1:num_blocks
        @set scheduler = scheduler
        block_elements = view(elements,
            element_offsets[block] + 1:element_offsets[block + 1])
        for (local_dof, dof) in enumerate(ids_per_block[block])
            slot = dof_offsets[block] + local_dof
            entry = entry_offsets[slot]
            for shape in BEAST.basisfunction(space, dof)
                local_element = searchsortedfirst(block_elements, shape.cellid)
                entry += 1
                entry_elements[entry] = Int32(local_element)
                entry_shapes[entry] = Int32(shape.refid)
                entry_coefficients[entry] = T(shape.coeff)
            end
        end
    end

    return entry_offsets, entry_elements, entry_shapes, entry_coefficients
end

function batched_worklist(assembler::GPUBlockAssembler,
    test_ids, trial_ids, block_elements)

    num_blocks = length(test_ids)
    test_offsets = zeros(Int, num_blocks + 1)
    trial_offsets = zeros(Int, num_blocks + 1)
    pair_offsets = zeros(Int, num_blocks + 1)
    row_offsets = zeros(Int, num_blocks + 1)
    column_offsets = zeros(Int, num_blocks + 1)
    cell_offsets = zeros(Int, num_blocks + 1)

    for block in 1:num_blocks
        elements = block_elements[block]
        test_offsets[block + 1] = test_offsets[block] + length(elements.test)
        trial_offsets[block + 1] =
            trial_offsets[block] + length(elements.trial)
        pair_offsets[block + 1] = pair_offsets[block] +
            length(elements.test) * length(elements.trial)
        row_offsets[block + 1] = row_offsets[block] + length(test_ids[block])
        column_offsets[block + 1] =
            column_offsets[block] + length(trial_ids[block])
        cell_offsets[block + 1] = cell_offsets[block] +
            length(test_ids[block]) * length(trial_ids[block])
    end

    test_elements = Vector{Int}(undef, test_offsets[end])
    trial_elements = Vector{Int}(undef, trial_offsets[end])
    scheduler = metadata_scheduler(num_blocks)
    @tasks for block in 1:num_blocks
        @set scheduler = scheduler
        elements = block_elements[block]
        copyto!(test_elements, test_offsets[block] + 1, elements.test, 1, length(elements.test))
        copyto!(trial_elements, trial_offsets[block] + 1, elements.trial, 1, length(elements.trial))
    end

    T = assembler.test_data.coefficient_type
    row_entries = batched_entry_table(assembler.test_space, test_ids,
        row_offsets, test_elements, test_offsets, T)
    column_entries = batched_entry_table(assembler.trial_space, trial_ids,
        column_offsets, trial_elements, trial_offsets, T)

    return (; num_blocks, test_elements, trial_elements,
        test_offsets, trial_offsets, pair_offsets,
        row_offsets, column_offsets, cell_offsets,
        row_entry_offsets=row_entries[1], row_entry_elements=row_entries[2],
        row_entry_shapes=row_entries[3], row_entry_coefficients=row_entries[4],
        column_entry_offsets=column_entries[1],
        column_entry_elements=column_entries[2],
        column_entry_shapes=column_entries[3],
        column_entry_coefficients=column_entries[4])
end

function scatter_batched_blocks!(blocks::AbstractVector{<:AbstractMatrix},
    output, worklist, hostbuffer=nothing)

    # A pinned `hostbuffer` (reused over the chunks) downloads several times faster
    # than a new pageable array.
    output_host = isnothing(hostbuffer) ? Array(output) :
        copyto!(hostbuffer, 1, output, 1, length(output))
    scheduler = worklist.cell_offsets[end] < 1 << 16 ? SerialScheduler() :
        DynamicScheduler()
    @tasks for block in 1:worklist.num_blocks
        @set scheduler = scheduler
        num_rows = worklist.row_offsets[block + 1] - worklist.row_offsets[block]
        num_columns = worklist.column_offsets[block + 1] -
            worklist.column_offsets[block]
        if !iszero(num_rows) && !iszero(num_columns)
            data = view(output_host,
                worklist.cell_offsets[block] + 1:worklist.cell_offsets[block + 1])
            copyto!(blocks[block], reshape(data, num_rows, num_columns))
        end
    end
    return blocks
end

# One kernel scatters an entire chunk into its device block views, including
# transposed views. Device descriptors retain each destination's strides.
function gpu_scatter_batched_blocks!(blocks, output, cells, rows, total)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= total
        block = locate_batched_block(index, cells, length(blocks))
        localindex = index - cells[block] - 1
        nrows = rows[block+1] - rows[block]
        row = mod(localindex, nrows) + 1
        col = div(localindex, nrows) + 1
        @inbounds blocks[block][row, col] = output[index]
    end
    return nothing
end

function scatter_batched_blocks!(
    blocks::AbstractVector{<:Union{CUDA.AnyCuMatrix,Transpose{<:Any,<:CUDA.AnyCuMatrix}}},
    output, worklist, hostbuffer=nothing)

    total = worklist.cell_offsets[end]
    total == 0 && return blocks
    destinations = CuArray(CUDA.cudaconvert.(blocks))
    cells = CuArray(worklist.cell_offsets)
    rows = CuArray(worklist.row_offsets)
    # Descriptors contain device pointers. Keep the destination owners alive
    # until the scatter finishes rather than relying on pointer ownership.
    GC.@preserve blocks output begin
        launch_gpu_kernel!(gpu_scatter_batched_blocks!, destinations, output,
            cells, rows, total; gpu_blocksize=256, problem_size=total)
        CUDA.synchronize()
    end
    return blocks
end

# Device copies of the pair enumeration of a chunk.
batched_pair_data(worklist) = (; pair_offsets=CuArray(worklist.pair_offsets),
    test_offsets=CuArray(worklist.test_offsets),
    trial_offsets=CuArray(worklist.trial_offsets),
    test_elements=CuArray(worklist.test_elements),
    trial_elements=CuArray(worklist.trial_elements))

# Touching pairs of a chunk: their batched pair indices, number of shared
# vertices and global key `(trial - 1) * num_test_elements + test`.
function batched_chunk_touching(assembler::GPUBlockAssembler, worklist)
    total_pairs = worklist.pair_offsets[end]
    (; pair_offsets, test_offsets, trial_offsets, test_elements,
        trial_elements) = batched_pair_data(worklist)
    labels = CuArray{UInt8}(undef, total_pairs)
    launch_gpu_kernel!(gpu_batched_classify!, labels, total_pairs,
        pair_offsets, test_offsets, trial_offsets,
        test_elements, trial_elements, worklist.num_blocks,
        assembler.test_data.elements, assembler.trial_data.elements;
        gpu_blocksize=256, problem_size=total_pairs)
    pairs_d = findall(!iszero, labels)
    pairs = Array(pairs_d)
    hits = Array(labels[pairs_d])
    num_test_elements = length(assembler.test_data.host_elements)
    keys = Vector{Int}(undef, length(pairs))
    for (k, pair) in enumerate(pairs)
        test, trial = batched_pair_elements(pair, worklist.pair_offsets,
            worklist.test_offsets, worklist.trial_offsets,
            worklist.test_elements, worklist.trial_elements, worklist.num_blocks)
        keys[k] = (trial - 1) * num_test_elements + test
    end
    return (; pairs, hits, keys)
end

# Run `f(device, assembler, item)` for `item in 1:num_items`; one task per
# device takes the next item when it is free, which balances blocks of
# different cost and devices of different load.
function batched_device_foreach(f, assemblers, num_items)
    queue = Channel{Int}(num_items)
    foreach(item -> put!(queue, item), 1:num_items)
    close(queue)
    @sync for (device, assembler) in enumerate(assemblers)
        Threads.@spawn begin
            CUDA.device!(assembler.device)
            for item in queue
                f(device, assembler, item)
            end
            # Each task has its own stream; finish before results are shared.
            CUDA.synchronize()
        end
    end
    return nothing
end

# Integrals of the touching pairs `test_indices[k]`, `trial_indices[k]` with
# `hits[k]` shared vertices, stored at position `k` of `ztouch`.
function batched_integrate_touching!(ztouch, assembler::GPUBlockAssembler,
    test_indices, trial_indices, hits; budget)

    num_test_shapes = assembler.test_data.num_shapes
    num_trial_shapes = assembler.trial_data.num_shapes
    T = eltype(ztouch)
    if isnothing(assembler.refinement)
        test_indices_d = CuArray(test_indices)
        trial_indices_d = CuArray(trial_indices)
        for class_hits in 1:3
            class = CuArray(findall(==(UInt8(class_hits)), hits))
            launch_gpu_kernel!(gpu_batched_integrate_sauterschwab!, ztouch,
                assembler.operator, class, length(class),
                test_indices_d, trial_indices_d,
                assembler.test_data.elements, assembler.trial_data.elements,
                refspace(assembler.test_space), refspace(assembler.trial_space),
                assembler.singular_rules[class_hits];
                gpu_blocksize=128, problem_size=length(class))
        end
    else
        # Bound the child staging of `gpu_refined_overwrite!` by `budget`.
        num_children = assembler.refinement.num_children
        slice = max(1, div(budget, num_children * num_test_shapes *
            num_trial_shapes * sizeof(T)))
        for range in Iterators.partition(eachindex(test_indices), slice)
            items = gpu_child_items(collect(range),
                test_indices[range], trial_indices[range],
                assembler.test_data.host_elements,
                assembler.refinement.host_child_elements, num_children,
                !isnothing(assembler.singular_rules))
            gpu_refined_overwrite!(ztouch, gpu_batched_child_store!, 0,
                assembler.operator, assembler.test_data.elements,
                assembler.test_data.shapes, assembler.refinement, items,
                assembler.singular_rules, num_test_shapes, num_trial_shapes,
                refspace(assembler.test_space), refspace(assembler.trial_space),
                assembler.test_data.quadrule, assembler.trial_data.quadrule;
                gpu_blocksize=128)
        end
    end
    return ztouch
end

# Integrals of the touching pairs of all `worklists`. Each distinct element pair
# is integrated once, in launches over the whole call rather than per chunk:
# per chunk there are too few touching pairs to fill a device. The distinct
# pairs are divided evenly over the devices and the result is copied to every
# device. Returns, per chunk, its touching pairs and their positions in
# `ztouch[device]`, or `nothing` without singular or refined pairs.
function batched_touching_integrals(assemblers, worklists; budget)
    assembler = first(assemblers)
    isnothing(assembler.singular_rules) && isnothing(assembler.refinement) &&
        return nothing

    chunks = Vector{NamedTuple{(:pairs, :hits, :keys),
        Tuple{Vector{Int},Vector{UInt8},Vector{Int}}}}(undef, length(worklists))
    batched_device_foreach(assemblers, length(worklists)) do _, assembler, chunk
        chunks[chunk] = batched_chunk_touching(assembler, worklists[chunk])
    end
    # `reduce` over a vector of vectors concatenates in one pass; over a
    # generator it copies pairwise.
    touching_keys = isempty(chunks) ? Int[] :
        unique!(sort!(reduce(vcat, [c.keys for c in chunks])))
    num_touching = length(touching_keys)
    touching_hits = zeros(UInt8, num_touching)
    positions = tmap(chunks; scheduler=DynamicScheduler()) do chunk
        searchsortedfirst.(Ref(touching_keys), chunk.keys)
    end
    for (chunk, p) in zip(chunks, positions)
        touching_hits[p] .= chunk.hits
    end

    num_test_elements = length(assembler.test_data.host_elements)
    test_indices = mod.(touching_keys .- 1, num_test_elements) .+ 1
    trial_indices = div.(touching_keys .- 1, num_test_elements) .+ 1
    num_entries = assembler.test_data.num_shapes * assembler.trial_data.num_shapes
    T = scalartype(assembler.operator,
        assembler.test_space, assembler.trial_space)

    num_devices = length(assemblers)
    ztouch = Vector{CuVector{T}}(undef, num_devices)
    if num_devices == 1
        ztouch[1] = batched_integrate_touching!(
            CuVector{T}(undef, num_touching * num_entries), assembler,
            test_indices, trial_indices, touching_hits; budget)
        # The chunks read `ztouch` from other tasks, i.e. other streams.
        CUDA.synchronize()
    else
        host = Vector{T}(undef, num_touching * num_entries)
        @sync for (device, assembler) in enumerate(assemblers)
            range = (div((device - 1) * num_touching, num_devices) + 1):div(
                device * num_touching, num_devices)
            isempty(range) && continue
            Threads.@spawn begin
                CUDA.device!(assembler.device)
                z = batched_integrate_touching!(
                    CuVector{T}(undef, length(range) * num_entries), assembler,
                    test_indices[range], trial_indices[range],
                    touching_hits[range]; budget)
                copyto!(host, (first(range) - 1) * num_entries + 1, z, 1,
                    length(z))
            end
        end
        @sync for (device, assembler) in enumerate(assemblers)
            Threads.@spawn begin
                CUDA.device!(assembler.device)
                ztouch[device] = CuVector{T}(host)
                CUDA.synchronize()
            end
        end
    end

    return (; chunks=[(; pairs=chunk.pairs, positions=p)
        for (chunk, p) in zip(chunks, positions)], ztouch)
end

function gpu_batched_blockassemble_chunk!(blocks, assembler::GPUBlockAssembler,
    worklist, touching, hostbuffer=nothing)

    num_test_shapes = assembler.test_data.num_shapes
    num_trial_shapes = assembler.trial_data.num_shapes
    T = scalartype(assembler.operator,
        assembler.test_space, assembler.trial_space)
    total_pairs = worklist.pair_offsets[end]
    total_cells = worklist.cell_offsets[end]

    zstage = CuArray{T}(undef,
        total_pairs * num_test_shapes * num_trial_shapes)
    output = CUDA.zeros(T, total_cells)

    (; pair_offsets, test_offsets, trial_offsets, test_elements,
        trial_elements) = batched_pair_data(worklist)

    launch_gpu_kernel!(gpu_batched_integrate_far!, zstage,
        assembler.operator, total_pairs,
        pair_offsets, test_offsets, trial_offsets,
        test_elements, trial_elements, worklist.num_blocks,
        assembler.test_data.elements, assembler.trial_data.elements,
        assembler.test_data.shapes, assembler.trial_data.shapes,
        refspace(assembler.test_space), refspace(assembler.trial_space),
        assembler.test_data.quadrule, assembler.trial_data.quadrule;
        gpu_blocksize=128, problem_size=total_pairs)

    if !isnothing(touching)
        launch_gpu_kernel!(gpu_batched_touching_gather!, zstage,
            CuArray(touching.pairs), CuArray(touching.positions),
            length(touching.pairs), touching.ztouch,
            num_test_shapes * num_trial_shapes;
            gpu_blocksize=256, problem_size=length(touching.pairs))
    end

    launch_gpu_kernel!(gpu_batched_project!, output, total_cells,
        CuArray(worklist.cell_offsets),
        CuArray(worklist.row_offsets), CuArray(worklist.column_offsets),
        pair_offsets, test_offsets, worklist.num_blocks,
        num_test_shapes, num_trial_shapes,
        CuArray(worklist.row_entry_offsets),
        CuArray(worklist.row_entry_elements),
        CuArray(worklist.row_entry_shapes),
        CuArray(worklist.row_entry_coefficients),
        CuArray(worklist.column_entry_offsets),
        CuArray(worklist.column_entry_elements),
        CuArray(worklist.column_entry_shapes),
        CuArray(worklist.column_entry_coefficients), zstage;
        gpu_blocksize=256, problem_size=total_cells)

    return scatter_batched_blocks!(blocks, output, worklist, hostbuffer)
end

function batched_block_elements(assembler::GPUBlockAssembler,
    test_ids, trial_ids)

    elements = Vector{NamedTuple{(:test, :trial),Tuple{Vector{Int},Vector{Int}}}}(
        undef, length(test_ids))
    scheduler = metadata_scheduler(length(test_ids))
    @tasks for block in eachindex(test_ids)
        @set scheduler = scheduler
        elements[block] = (
            test=BEAST.active_element_ids(
                assembler.test_space, test_ids[block]),
            trial=BEAST.active_element_ids(
                assembler.trial_space, trial_ids[block]),
        )
    end
    return elements
end

function batched_block_chunks(assembler::GPUBlockAssembler,
    block_elements; budget=1 << 30)

    budget > 0 || throw(ArgumentError("GPU block budget must be positive"))
    bytes_per_pair = assembler.test_data.num_shapes *
        assembler.trial_data.num_shapes *
        sizeof(scalartype(assembler.operator,
            assembler.test_space, assembler.trial_space))

    chunks = UnitRange{Int}[]
    first_block = 1
    bytes = 0
    for block in eachindex(block_elements)
        elements = block_elements[block]
        block_bytes = length(elements.test) * length(elements.trial) *
            bytes_per_pair
        if bytes + block_bytes > budget && block > first_block
            push!(chunks, first_block:block - 1)
            first_block = block
            bytes = 0
        end
        bytes += block_bytes
    end
    first_block <= length(block_elements) &&
        push!(chunks, first_block:length(block_elements))
    return chunks
end

function validate_batched_blocks(blocks, test_ids, trial_ids)
    length(blocks) == length(test_ids) == length(trial_ids) ||
        throw(DimensionMismatch("blocks and index collections must have equal length"))
    for block in eachindex(blocks)
        size(blocks[block]) ==
            (length(test_ids[block]), length(trial_ids[block])) ||
            throw(DimensionMismatch(
                "destination size does not match block indices"))
    end
    return nothing
end

# Row strips of the test functions `ids` whose element pairs fit `budget`, where
# every active test element costs `bytes_per_test_element` (all trial elements
# of the block). Rows are added while the strip's active test elements fit; with
# large supports (e.g. BC) these do not shrink in proportion to the rows. A
# single row that alone exceeds `budget` forms its own strip.
function budget_row_strips(space, ids, bytes_per_test_element, budget)
    max_elements = max(1, div(budget, bytes_per_test_element))
    strips = UnitRange{Int}[]
    elements = Set{Int}()
    first_row = 1
    for (row, id) in enumerate(ids)
        cells = [shape.cellid for shape in BEAST.basisfunction(space, id)]
        new_elements = count(cell -> !(cell in elements), unique(cells))
        if row > first_row && length(elements) + new_elements > max_elements
            push!(strips, first_row:(row - 1))
            first_row = row
            empty!(elements)
        end
        union!(elements, cells)
    end
    push!(strips, first_row:length(ids))
    return strips
end

# Splits host blocks whose element pairs exceed `budget` into row strips that write into
# views of the destination. The chunks group whole blocks only, so without this a single
# large block (e.g. a near-field block of a refined BC test space) is staged at once and
# can exceed the device memory. Device-resident destinations are left as they are.
function split_oversized_blocks(assembler::GPUBlockAssembler,
    blocks, test_ids, trial_ids, block_elements; budget=1 << 30)

    budget > 0 || throw(ArgumentError("GPU block budget must be positive"))
    bytes_per_pair = assembler.test_data.num_shapes *
        assembler.trial_data.num_shapes *
        sizeof(scalartype(assembler.operator,
            assembler.test_space, assembler.trial_space))
    nstrips = [cld(length(e.test) * length(e.trial) * bytes_per_pair, budget)
        for e in block_elements]
    device_block = Union{CUDA.AnyCuMatrix,Transpose{<:Any,<:CUDA.AnyCuMatrix}}
    (all(<=(1), nstrips) || any(block -> block isa device_block, blocks)) &&
        return blocks, test_ids, trial_ids, block_elements

    # Host destinations may also be strided or reshaped views into shared storage.
    subblocks = AbstractMatrix{eltype(first(blocks))}[]
    subtest = Vector{Int}[]
    subtrial = Vector{Int}[]
    for block in eachindex(blocks)
        isempty(blocks[block]) && continue
        rows = 1:length(test_ids[block])
        strips = nstrips[block] <= 1 ? [rows] :
            budget_row_strips(assembler.test_space, test_ids[block],
                length(block_elements[block].trial) * bytes_per_pair, budget)
        for strip in strips
            push!(subblocks, view(blocks[block], strip, :))
            push!(subtest, collect(test_ids[block][strip]))
            push!(subtrial, collect(trial_ids[block]))
        end
    end
    return subblocks, subtest, subtrial,
        batched_block_elements(assembler, subtest, subtrial)
end

function gpu_batched_blockassemble!(blocks, assembler::GPUBlockAssembler,
    test_ids, trial_ids; budget=1 << 30)

    return gpu_batched_blockassemble!(blocks, [assembler], test_ids, trial_ids;
        budget)
end

function gpu_batched_blockassemble(assembler::GPUBlockAssembler,
    test_ids, trial_ids; kwargs...)

    length(test_ids) == length(trial_ids) ||
        throw(DimensionMismatch("index collections must have equal length"))
    T = scalartype(assembler.operator,
        assembler.test_space, assembler.trial_space)
    blocks = [zeros(T, length(test_ids[block]), length(trial_ids[block]))
        for block in eachindex(test_ids)]
    return gpu_batched_blockassemble!(
        blocks, assembler, test_ids, trial_ids; kwargs...)
end

function gpu_blockassemblers(operator::IntegralOperator,
    test_space::Space, trial_space::Space; devices, kwargs...)

    devices = collect(devices)
    isempty(devices) && throw(ArgumentError("at least one CUDA device is required"))
    test_elements = _gpu_block_elements(test_space)
    trial_elements = test_space === trial_space ? test_elements : _gpu_block_elements(trial_space)
    tasks = map(devices) do device
        Threads.@spawn gpu_blockassembler(operator, test_space, trial_space;
            device, test_elements, trial_elements, kwargs...)
    end
    return fetch.(tasks)
end

function gpu_batched_blockassemble!(blocks,
    assemblers::AbstractVector{<:GPUBlockAssembler}, test_ids, trial_ids;
    budget=1 << 30)

    isempty(assemblers) &&
        throw(ArgumentError("at least one GPU block assembler is required"))
    validate_batched_blocks(blocks, test_ids, trial_ids)
    isempty(blocks) && return blocks

    # Device-resident destinations are written by kernels on the first device.
    device_block = Union{CUDA.AnyCuMatrix,Transpose{<:Any,<:CUDA.AnyCuMatrix}}
    any(block -> block isa device_block, blocks) &&
        (assemblers = assemblers[1:1])

    destinations = blocks
    assembler = first(assemblers)
    CUDA.device!(assembler.device)
    block_elements = batched_block_elements(assembler, test_ids, trial_ids)
    blocks, test_ids, trial_ids, block_elements = split_oversized_blocks(
        assembler, blocks, test_ids, trial_ids, block_elements; budget)
    chunks = batched_block_chunks(assembler, block_elements; budget)
    # Host-only work, one chunk per task. The `let` avoids capturing the
    # rebound (boxed) index collections.
    worklists = let test_ids = test_ids, trial_ids = trial_ids,
            block_elements = block_elements
        tmap(chunks; scheduler=DynamicScheduler()) do chunk
            batched_worklist(assembler, view(test_ids, chunk),
                view(trial_ids, chunk), view(block_elements, chunk))
        end
    end
    touching = batched_touching_integrals(assemblers, worklists; budget)
    # One pinned download buffer per device for host destinations, sized for the
    # largest chunk and allocated by that device's task.
    hostdestinations = !any(block -> block isa device_block, blocks)
    max_cells = maximum(worklist -> worklist.cell_offsets[end], worklists)
    hostbuffers = Vector{Vector{eltype(first(blocks))}}(undef, length(assemblers))
    batched_device_foreach(assemblers, length(chunks)) do device, assembler, chunk
        chunk_touching = isnothing(touching) ? nothing :
            (; touching.chunks[chunk]..., ztouch=touching.ztouch[device])
        hostbuffer = nothing
        if hostdestinations
            isassigned(hostbuffers, device) || (hostbuffers[device] =
                CUDA.pin(Vector{eltype(first(blocks))}(undef, max_cells)))
            hostbuffer = hostbuffers[device]
        end
        gpu_batched_blockassemble_chunk!(view(blocks, chunks[chunk]), assembler,
            worklists[chunk], chunk_touching, hostbuffer)
    end
    return destinations
end

function gpu_batched_blockassemble(
    assemblers::AbstractVector{<:GPUBlockAssembler}, test_ids, trial_ids;
    kwargs...)

    isempty(assemblers) &&
        throw(ArgumentError("at least one GPU block assembler is required"))
    length(test_ids) == length(trial_ids) ||
        throw(DimensionMismatch("index collections must have equal length"))
    assembler = first(assemblers)
    T = scalartype(assembler.operator,
        assembler.test_space, assembler.trial_space)
    blocks = [zeros(T, length(test_ids[block]), length(trial_ids[block]))
        for block in eachindex(test_ids)]
    return gpu_batched_blockassemble!(
        blocks, assemblers, test_ids, trial_ids; kwargs...)
end
