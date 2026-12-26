module Tiling

# -----------
# Tile object
# -----------

export Tile

"""
    Tile{size, names, T}

A [`Tile`](@ref) represents a part of a multidimensional tensor that is
contiguous and aligned to the tensor's dimensions.

Note that the dimensions of this [`Tile`](@ref) are named. Similar to a
[`NamedTuple`](@ref), the names are stored as a type parameter `names`.

A [`Tile`](@ref) contains several fields:
- `index`: A [`NamedTuple`](@ref) that represents the "first" multidimensional
           index of the parent tensor that this tile contains.
- `base`: The part of the `index` that depends on runtime values, such as the
          `threadIdx`.
- `offset`: The part of the `index` that is known at compile-time.
- `size`: A [`NamedTuple`](@ref) representing the size of the tile along each
          dimension.

You can also project a [`Tile`](@ref) (i.e. drop certain dimensions) by
accessing a special "field" of which the name is derived from the dimensions
you intend to keep.

For example, to drop the `K` dimension of a tile containing `M`, `N` and `K`
dimensions, you can use the syntax `tile.MN`.
"""
struct Tile{size, names, T}
    base::NamedTuple{names, T}
    offset::NamedTuple{names, T}
end

@inline _size(tile::Tile{size, names, T}) where {size, names, T} = size
@inline _names(tile::Tile{size, names, T}) where {size, names, T} = names

"""
    Tile(; kw_args...)

Creates a new [`Tile`](@ref) of the given `size`, with zero `base` and
`offset`. The `size` for each dimension must be specified by a keyword
argument.

# Example
```julia
GemmKernels.Tiling.Tile(M = 24, N = 16, K = 4)
```
"""
Tile(; kw_args...) = Tile((; kw_args...))

"""
    Tile(size::NamedTuple{names, T})

Creates a new [`Tile`](@ref) of the given `size`, with zero `base` and
`offset`.

# Arguments
- `size`: A `NamedTuple` representing the size of the [`Tile`](@ref).

# Example
```julia
GemmKernels.Tiling.Tile((M = 24, N = 16, K = 4))
```
"""
@inline Tile(size::NamedTuple{names, T}) where {names, T} = Tile{size, names, T}(map(x -> 0, size), map(x -> 0, size))

# ------------
# Pretty print
# ------------

function Base.show(io::IO, tile::Tile{size, names, T}) where {size, names, T}
    print(io, "base:   ", tile.base, '\n')
    print(io, "offset: ", tile.offset, '\n')
    print(io, "size:   ", tile.size)
end

# --------------------------
# Projection & transposition
# --------------------------

@inline _projection_impl(base::NamedTuple{names, T}, offset::NamedTuple{names, T}, size::NamedTuple{names, T}) where {names, T} = Tile{size, names, T}(base, offset)

@generated function _getproperty_impl(tile::Tile{size, names, T}, ::Val{sym}) where {names, T, sym, size}
    if sym == :base || sym == :offset
        # fields
        return :(getfield(tile, sym))
    elseif sym == :size
        # size
        return size
    elseif sym == :index
        # index: sum of base and offset
        return :(map(+, getfield(tile, :base), getfield(tile, :offset)))
    else
        # tile projection
        sym_str = String(sym)
        names = ntuple(i -> Symbol(sym_str[i]), length(sym_str))
        return :( _projection_impl(NamedTuple{$names}(getfield(tile, :base)),
                                   NamedTuple{$names}(getfield(tile, :offset)),
                                   NamedTuple{$names}(size)) )
    end
end

@generated function Base.transpose(tile::Tile{size, names, T}) where {names, T, size}
    new_names = reverse(names)
    return :( _projection_impl(NamedTuple{$new_names}(tile.base), NamedTuple{$new_names}(tile.offset), NamedTuple{$new_names}(size)) )
end

@inline Base.getproperty(tile::Tile{size, names, T}, sym::Symbol) where {names, T, size} = _getproperty_impl(tile, Val(sym))

# -------------
# Linearisation
# -------------

export linearise

"""
    linearise(coord, dims)

Convert a multidimensional coordinate to a linear index with respect to a
tensor with dimensions `dims`.

# Arguments
- `coord`: The coordinate (base, offset, or index) to linearise.
- `dims`: The dimensions of the parent tensor.
"""
@inline function linearise(coord, dims)
    ind = Tuple(coord) .+ 1
    @inbounds return LinearIndices(Tuple(dims))[ind...]
end

# -----------
# Translation
# -----------

export translate_base, translate_offset

"""
    translate_base(tile, offset)

Translate (i.e. move) a [`Tile`](@ref) by a constant `offset`.
The `offset` is added to the [`Tile`](@ref)'s base.

# Arguments
- `tile`: The [`Tile`](@ref) to translate.
- `offset`: The `offset` in each dimension.
"""
function translate_base end

"""
    translate_offset(tile, offset)

Translate (i.e. move) a [`Tile`](@ref) by a constant `offset`.
The `offset` is added to the [`Tile`](@ref)'s base.

# Arguments
- `tile`: The [`Tile`](@ref) to translate.
- `offset`: The `offset` in each dimension.
"""
function translate_offset end

@inline function translate_base(tile::Tile{size, names, T}, offset::NamedTuple{names, T}) where {names, T, size}
    new_base = map(+, tile.base, offset)
    return Tile{size, names, T}(new_base, tile.offset)
end

@inline translate_base(tile::Tile{size, names, T}, offset::Tuple) where {names, T, size} = translate_base(tile, NamedTuple{names}(offset))

@inline function translate_offset(tile::Tile{size, names, T}, offset::NamedTuple{names, T}) where {names, T, size}
    new_offset = map(+, tile.offset, offset)
    return Tile{size, names, T}(tile.base, new_offset)
end

@inline translate_offset(tile::Tile{size, names, T}, offset::Tuple) where {names, T, size} = translate_offset(tile, NamedTuple{names}(offset))

# -------------
# TileIterators
# -------------

export TileIterator

"""
    TileIterator{names, T, N, R}

A [`TileIterator`](@ref) represents an iterator over a set of [`Tile`](@ref)s.

See also: [`subdivide`](@ref), [`parallelise`](@ref).
"""
struct TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}
    parent::Tile{parent_size, names, T}
    subtile_indices::S
    idx::Int32
end

# ----------------
# Parallelisation
# ----------------

export parallelise, subdivide, shares_evenly

"""
    parallelise(tile, tiling_size, idx, size)

Split the given `tile` in subtiles of size `tiling_size` across a group of
cooperating entities (e.g. warps, threads, ...).

Unlike [`subdivide`](@ref), the `tile` need not be completely covered by
`count` tiles of size `tiling_size`. If that's not the case, the subtiles
are evenly parallelised across all cooperating entities (see [`shares_evenly`](@ref)).

Returns a [`TileIterator`](@ref) that iterates over the [`Tile`](@ref)s of
the calling entity.

# Arguments
- `tile`: The [`Tile`](@ref) to parallelise.
- `tiling_size`: A `NamedTuple` indicating the size of a subtile along each dimension.
- `idx`: The identity of the calling entity.
- `count`: The number of cooperating entities.
"""
@inline function parallelise(tile::Tile{size, names, T}, tiling_size::Tile{tile_sz, names, T}, idx, idxs, col_major::Bool=true) where {names, T, size, tile_sz}
    # Transpose
    tile = col_major ? tile : transpose(tile)
    tiling_size = col_major ? tiling_size : transpose(tiling_size)

    # Number of tiles along each dimension
    num_tiles = map(div, Tuple(_size(tile)), Tuple(_size(tiling_size)))

    parent = tile
    subtile_indices = CartesianIndices(num_tiles)

    return TileIterator{_size(tiling_size), _size(tile), _names(tile), T, typeof(subtile_indices), idxs, col_major}(parent, subtile_indices, convert(Int32, idx))
end

"""
    subdivide(tile, tiling_size, idx, count)

Split the given `tile` in subtiles of size `tiling_size` across a group of
`count` cooperating entities (e.g. warps, threads, ...).

The given `tile` must be completely covered by `count` tiles of size
`tiling_size`.

Returns the [`Tile`](@ref) that the calling entity is responsible for.

# Arguments
- `tile`: The [`Tile`](@ref) to subdivide.
- `tiling_size`: A `NamedTuple` indicating the size of a subtile along each dimension.
- `idx`: The identity of the calling entity.
- `count`: The number of cooperating entities.
"""
@inline function subdivide(tile::Tile{size, names, T}, tiling_size::Tile{tile_sz, names, T}, idx, count) where {names, T, size, tile_sz}
    iter = iterate(parallelise(tile, tiling_size, idx, count))::Tuple{Tile,Any}
    @boundscheck begin
        iter === nothing && throw(BoundsError())
    end
    @inbounds iter[1]
end

@inline function Base.iterate(it::TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}, state = 1) where {tile_size, parent_size, names, T, S, idxs, col_major}
    if idxs > length(it.subtile_indices) && it.idx > length(it.subtile_indices)
        # the number of cooperating entities exceeds the number of subtiles.
        # the short-circuiting check against a static value is crucial for performance,
        # as it allows removing the dynamic check in many cases.
        return nothing
    end
    if state > length(it.subtile_indices)
        # we've exhausted the iterator
        return nothing
    end

    return (tile_at_state(it, state), state + idxs)
end

# How `count` entities share a grid of `num_tiles` tiles. A tile's position is the sum of a base,
# which depends on the entity (a run-time value), and an offset, which depends on the iteration (a
# constant once the loop is unrolled). Numbering the tiles column-major, with entity `idx` taking
# tiles idx, idx + count, idx + 2count, ..., the positions of `idx` and of the multiple of `count`
# only add up to the position of their sum if no dimension carries into the next, i.e. if in every
# dimension the number of (remaining) entities divides the number of tiles or the other way
# around: always for powers of two, but not for 4 entities and 3 x 4 tiles. (Before, such block
# shapes silently gave wrong results.)
function carry_free(num_tiles, count)
    count >= prod(num_tiles) && return true     # one tile per entity at most
    for n in num_tiles
        if count % n == 0
            count ÷= n
        else
            return n % count == 0
        end
    end
    return true
end

"""
    entity_split(num_tiles, count)

The number of entities along each dimension, such that `count` entities in that arrangement share
a grid of `num_tiles` tiles evenly (each number divides the number of tiles along its dimension),
with as many as possible along the first dimensions; or `nothing` if there is none.
"""
function entity_split(num_tiles::Tuple, count::Integer)
    isempty(num_tiles) && return count == 1 ? () : nothing
    for e in gcd(first(num_tiles), count):-1:1
        first(num_tiles) % e == 0 && count % e == 0 || continue
        rest = entity_split(Base.tail(num_tiles), count ÷ e)
        rest === nothing || return (e, rest...)
    end
    return nothing
end

"""
    shares_evenly(num_tiles, count)

Whether [`parallelise`](@ref) can divide a grid of `num_tiles` tiles over `count` entities: evenly,
or at most one tile per entity.
"""
shares_evenly(num_tiles::Tuple, count::Integer) =
    count >= prod(num_tiles) || (prod(num_tiles) % count == 0 && (carry_free(num_tiles, count) || entity_split(num_tiles, count) !== nothing))

# the entity_split of an iterator that needs one, or nothing where the numbering above does
@generated function iterator_split(::TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}) where {tile_size, parent_size, names, T, S, idxs, col_major}
    num_tiles = map(div, Tuple(parent_size), Tuple(tile_size))
    carry_free(num_tiles, idxs) && return :(nothing)
    split = entity_split(num_tiles, idxs)
    split === nothing && error("$idxs entities cannot share $(join(num_tiles, " x ")) tiles evenly")
    return :($split)
end

# The base and offset, in tiles, of the calling entity's tile at iterator state `state`, with
# `split` entities along each dimension: entity (e1, e2, ...) takes every split[i]-th tile along
# dimension i, from e_i on. (The entity's and the iteration's position both column-major.)
@inline split_position(idx, ::Tuple{}) = ()
@inline split_position(idx, extents::Tuple) =
    (Int((idx % UInt32) % (first(extents) % UInt32)), split_position((idx % UInt32) ÷ (first(extents) % UInt32), Base.tail(extents))...)

# The tile of the calling entity at iterator state `state` (1, 1 + idxs, 1 + 2idxs, ...).
@inline function tile_at_state(it::TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}, state) where {tile_size, parent_size, names, T, S, idxs, col_major}
    split = iterator_split(it)
    if split === nothing
        # Calculate base and offset in number of tiles
        @inbounds base   = Tuple(it.parent.base)   .+ (Tuple(it.subtile_indices[it.idx]) .- 1) .* Tuple(tile_size)
        @inbounds offset = Tuple(it.parent.offset) .+ (Tuple(it.subtile_indices[state])  .- 1) .* Tuple(tile_size)
    else
        own = map(div, size(it.subtile_indices), split)    # tiles per entity along each dimension
        base   = Tuple(it.parent.base)   .+ split_position(it.idx - 1, split) .* Tuple(tile_size)
        offset = Tuple(it.parent.offset) .+ split_position((state - 1) ÷ idxs, own) .* split .* Tuple(tile_size)
    end

    # Create tile
    tile = Tile{tile_size, names, T}(NamedTuple{names, T}(base), NamedTuple{names, T}(offset))

    # Transpose
    return col_major ? tile : transpose(tile)
end

# ------------------
# Counted tile loops
# ------------------

# Julia lowers `for x = it` through `iterate`, which returns `nothing` or `(x, state)`. After
# inlining, the loop latch tests the exit condition twice (once in `iterate`, once on its
# result). On targets with branch divergence (NVPTX) LLVM's JumpThreading and SimplifyCFG do
# not merge the two tests, so ScalarEvolution finds no trip count and `@loopinfo unroll` loops
# over a TileIterator stay rolled whenever they run more than once. `@tileloop` can instead
# emit such loops as counted loops (`for k = 1:n`, n the static number of tiles), which LLVM
# unrolls fully. Retuned with them, the best kernels of the 48 TCs were 4.4% faster in geomean
# on an RTX 2080 Ti and 3.8% on an RTX 4070 (p50, 10 December 2026). Timing both forms of every
# phase-3 candidate of all 48 TCs found the rolled form faster by at most 0.3% and 0.5% (p51), so
# counted loops are the default (11 December 2026); :tunable stays an option.

export @tileloop

"""
    tile_loop_mode()

How [`@tileloop`](@ref) emits loops over a [`TileIterator`](@ref):

- `:off`: as `@loopinfo unroll` loops over the iterator, as before 11 December 2026;
- `:on` (the default): as counted loops;
- `:tunable`: as each kernel configuration says (`Config`'s `counted_tile_loops`).

Set it with [`set_tile_loop_mode!`](@ref), before any kernel is compiled.
"""
@inline tile_loop_mode() = :on

const TILE_LOOP_MODES = (:off, :on, :tunable)

"""
    set_tile_loop_mode!(mode::Symbol)

Sets [`tile_loop_mode`](@ref) to `:off`, `:on` or `:tunable`, by redefining it (so that kernels
compiled afterwards see a constant). Not during precompilation.
"""
function set_tile_loop_mode!(mode::Symbol)
    mode in TILE_LOOP_MODES || throw(ArgumentError("tile loop mode $mode: not one of $TILE_LOOP_MODES"))
    tile_loop_mode() === mode && return mode
    @eval Tiling tile_loop_mode() = $(QuoteNode(mode))
    return mode
end

# the per-configuration choice: from a configuration (anything with a `counted_tile_loops`
# property, i.e. GemmKernels.Config), a Bool, or nothing (none: rolled)
@inline tile_loop_choice(::Nothing) = false
@inline tile_loop_choice(counted::Bool) = counted
@inline tile_loop_choice(conf) = conf.counted_tile_loops

@inline function use_counted_loop(it, choice)
    it isa TileIterator || return false
    mode = tile_loop_mode()
    return mode === :on || (mode === :tunable && tile_loop_choice(choice))
end

# The number of tiles the calling entity iterates over.
@inline function tile_count(it::TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}) where {tile_size, parent_size, names, T, S, idxs, col_major}
    n = length(it.subtile_indices)
    (idxs > n && it.idx > n) && return 0
    return cld(n, idxs)
end

# The `k`-th tile (k = 1, 2, ...) the calling entity iterates over.
@inline tile_at(it::TileIterator{tile_size, parent_size, names, T, S, idxs, col_major}, k) where {tile_size, parent_size, names, T, S, idxs, col_major} =
    tile_at_state(it, 1 + (k - 1) * idxs)

const UNROLL_LOOPINFO = (Symbol("llvm.loop.unroll.enable"), 1)

"""
    @tileloop for x = iterator
        ...
    end

    @tileloop for (i, x) = enumerate(iterator)
        ...
    end

    @tileloop conf for x = iterator
        ...
    end

A `@loopinfo unroll` loop. If `iterator` is a [`TileIterator`](@ref) and [`tile_loop_mode`](@ref)
is `:on`, or `:tunable` and the configuration `conf` (a `GemmKernels.Config`, or a Bool) asks for
it, the loop is emitted as a counted loop instead. Without `conf`, `:tunable` keeps it rolled.
"""
macro tileloop(ex)
    return tileloop(nothing, ex)
end

macro tileloop(conf, ex)
    return tileloop(conf, ex)
end

function tileloop(conf, ex)
    (ex isa Expr && ex.head === :for) || error("@tileloop needs a for loop")
    spec, body = ex.args
    (spec isa Expr && spec.head === :(=) && length(spec.args) == 2) ||
        error("@tileloop needs a for loop over a single iterator")
    var, itr = spec.args
    it, k = gensym(:it), gensym(:k)
    # `for (i, x) = enumerate(iterator)` is supported too
    enumerated = itr isa Expr && itr.head === :call && itr.args[1] === :enumerate &&
                 length(itr.args) == 2 && var isa Expr && var.head === :tuple && length(var.args) == 2
    if enumerated
        itr = itr.args[2]
        bindings = Expr(:block, Expr(:(=), var.args[1], k), Expr(:(=), var.args[2], :($tile_at($it, $k))))
        iterated_itr = :(enumerate($it))
    else
        bindings = Expr(:(=), var, :($tile_at($it, $k)))
        iterated_itr = it
    end
    # (as @loopinfo unroll: loop metadata at the end of the loop body)
    iterated = Expr(:for, Expr(:(=), var, iterated_itr),
                    Expr(:block, body, Expr(:loopinfo, UNROLL_LOOPINFO)))
    # (a `for` over 1:n, as the other loops of the kernels: Julia keeps the loop-carried values,
    # e.g. the accumulators, as it does for those, and LLVM computes 1:n's trip count)
    counted = Expr(:for, Expr(:(=), k, :(1:$tile_count($it))),
                   Expr(:block, Expr(:let, bindings, body), Expr(:loopinfo, UNROLL_LOOPINFO)))
    esc(quote
        let $it = $itr
            if $use_counted_loop($it, $conf)
                $counted
            else
                $iterated
            end
        end
        nothing
    end)
end

end
