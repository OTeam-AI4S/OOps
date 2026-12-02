# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import maximum_nan, negate_float_bits, paged_program_id, row_offset


@triton.jit
def _det3(a, b, c, d, e, f, g, h, i):
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


@triton.jit
def _symdet(a, b, c, d, e, f):
    return _det3(a, b, c, b, d, e, c, e, f)


@triton.jit
def _vector_from_cofactor(a, b, c, d, e, f, x, y, z, determinant):
    # Recover the other three components relative to the selected component.
    vx = _det3(-x, b, c, -y, d, e, -z, e, f)
    vy = _det3(a, -x, c, b, -y, e, c, -z, f)
    vz = _det3(a, b, -x, b, d, -y, c, e, -z)
    inv = 1.0 / tl.sqrt(tl.maximum(determinant * determinant + vx * vx + vy * vy + vz * vz, 1e-100))
    return determinant * inv, vx * inv, vy * inv, vz * inv


@triton.jit
def _max_abs3(a, b, c):
    return tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.abs(c))


@triton.jit
def _reciprocal_newton_f64(denominator):
    # Hardware MUFU seed (~2^-29) + one Newton-Raphson step (~2^-58 < 0.5 ULP).
    y0 = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f64 $0, $1;",
        constraints="=d,d",
        args=[denominator],
        dtype=tl.float64,
        is_pure=True,
        pack=1,
    )
    return y0 + y0 * (1.0 - denominator * y0)


@triton.jit
def _optimal_quaternion(hxx, hxy, hxz, hyx, hyy, hyz, hzx, hzy, hzz):
    matrix_scale = tl.maximum(
        tl.maximum(_max_abs3(hxx, hxy, hxz), _max_abs3(hyx, hyy, hyz)),
        _max_abs3(hzx, hzy, hzz),
    )
    inv = 1.0 / tl.where(matrix_scale > 0, matrix_scale, 1.0)
    hxx, hxy, hxz = hxx * inv, hxy * inv, hxz * inv
    hyx, hyy, hyz = hyx * inv, hyy * inv, hyz * inv
    hzx, hzy, hzz = hzx * inv, hzy * inv, hzz * inv

    d0, d1 = hxx + hyy + hzz, hxx - hyy - hzz
    d2, d3 = hyy - hxx - hzz, hzz - hxx - hyy
    a, b, c = hzy - hyz, hxz - hzx, hyx - hxy
    d, e, f = hxy + hyx, hxz + hzx, hyz + hzy

    # The quaternion characteristic polynomial uses the covariance directly.
    # Theobald (2005), https://doi.org/10.1107/S0108767305015266
    u = hxx * hxx + hyx * hyx + hzx * hzx
    v = hxy * hxy + hyy * hyy + hzy * hzy
    w = hxz * hxz + hyz * hyz + hzz * hzz
    uv = hxx * hxy + hyx * hyy + hzx * hzy
    uw = hxx * hxz + hyx * hyz + hzx * hzz
    vw = hxy * hxz + hyy * hyz + hzy * hzz
    c2 = -2.0 * (u + v + w)
    c1 = -8.0 * _det3(hxx, hxy, hxz, hyx, hyy, hyz, hzx, hzy, hzz)
    c0 = u * (u - 2.0 * v) + v * (v - 2.0 * w) + w * (w - 2.0 * u) + 4.0 * (uv * uv + uw * uw + vw * vw)
    upper = tl.maximum(
        tl.maximum(tl.abs(d0) + tl.abs(a) + tl.abs(b) + tl.abs(c), tl.abs(d1) + tl.abs(a) + tl.abs(d) + tl.abs(e)),
        tl.maximum(tl.abs(d2) + tl.abs(b) + tl.abs(d) + tl.abs(f), tl.abs(d3) + tl.abs(c) + tl.abs(e) + tl.abs(f)),
    )
    # Newton iteration from a Gershgorin upper bound targets the largest root.
    root = upper * (1.0 + 1e-14)
    step = 0
    delta = tl.full((), 1.0, tl.float64)
    while (step < 32) & (tl.abs(delta) > 1e-13):
        root2 = root * root
        slope = (4.0 * root2 + 2.0 * c2) * root + c1
        delta = ((root2 + c2) * root2 + c1 * root + c0) / tl.where(slope > 1e-14, slope, 1.0)
        root -= delta
        step += 1
    slope = (4.0 * root * root + 2.0 * c2) * root + c1

    m0, m1, m2, m3 = d0 - root, d1 - root, d2 - root, d3 - root
    p0, p1 = _symdet(m1, d, e, m2, f, m3), _symdet(m0, b, c, m2, f, m3)
    p2, p3 = _symdet(m0, a, c, m1, e, m3), _symdet(m0, a, b, m1, d, m2)
    l0, l1, l2, l3 = tl.abs(p0), tl.abs(p1), tl.abs(p2), tl.abs(p3)
    largest = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
    if largest == l0:
        qw, qx, qy, qz = _vector_from_cofactor(m1, d, e, m2, f, m3, a, b, c, p0)
    elif largest == l1:
        qx, qw, qy, qz = _vector_from_cofactor(m0, b, c, m2, f, m3, a, d, e, p1)
    elif largest == l2:
        qy, qw, qx, qz = _vector_from_cofactor(m0, a, c, m1, e, m3, b, d, f, p2)
    else:
        qz, qw, qx, qy = _vector_from_cofactor(m0, a, b, m1, d, m2, c, e, f, p3)

    r0 = m0 * qw + a * qx + b * qy + c * qz
    r1 = a * qw + m1 * qx + d * qy + e * qz
    r2 = b * qw + d * qx + m2 * qy + f * qz
    r3 = c * qw + e * qx + f * qy + m3 * qz
    residual = tl.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3)
    # At the largest root, p' is the product of the three gaps.
    # Each gap is at most twice the Gershgorin norm bound.
    separation = slope / tl.maximum(4.0 * upper * upper, 1e-12)
    rotation_error = 2.0 * (residual + 2e-14 * upper) / tl.maximum(separation, 1e-12)
    rotation_sensitive = ~(
        (matrix_scale > 0) & (root > 0) & (largest > 1e-10) & (tl.abs(delta) <= 1e-12) & (rotation_error < 1e-7)
    )
    return qw, qx, qy, qz, rotation_error, separation * matrix_scale, rotation_sensitive


@triton.jit
def _rotation_matrix_and_error(transform, extent):
    mx, my, mz, nx, ny, nz, w, x, y, z, rotation_error, separation_gap, rotation_sensitive = transform
    tx2, ty2, tz2 = 2.0 * x, 2.0 * y, 2.0 * z
    r00 = 1.0 - (ty2 * y + tz2 * z)
    r01 = tx2 * y - tz2 * w
    r02 = tx2 * z + ty2 * w
    r10 = tx2 * y + tz2 * w
    r11 = 1.0 - (tx2 * x + tz2 * z)
    r12 = ty2 * z - tx2 * w
    r20 = tx2 * z - ty2 * w
    r21 = ty2 * z + tx2 * w
    r22 = 1.0 - (tx2 * x + ty2 * y)
    error_slope = 1e-11 + 16.0 * rotation_error
    error_intercept = error_slope + 1e-12 * extent
    return (
        mx,
        my,
        mz,
        nx,
        ny,
        nz,
        r00,
        r01,
        r02,
        r10,
        r11,
        r12,
        r20,
        r21,
        r22,
        error_slope,
        error_intercept,
        separation_gap,
        rotation_sensitive,
    )


@triton.jit
def _sum_where(values, mask):
    return tl.sum(tl.where(mask, values, 0.0), 0)


@triton.jit(do_not_specialize=("size", "row_start", "program_start"))
def _prepare_points(
    predicted_ptr,
    reference_ptr,
    paired_ptr,
    scale_input_ptr,
    search_cutoff_input_ptr,
    coordinates_ptr,
    available_ptr,
    extent_ptr,
    scale_ptr,
    search_cutoff_ptr,
    ranks_ptr,
    size,
    row_start,
    batch_shape,
    predicted_batch_strides,
    reference_batch_strides,
    paired_batch_strides,
    scale_batch_strides,
    search_cutoff_batch_strides,
    predicted_position_stride,
    predicted_channel_stride,
    reference_position_stride,
    reference_channel_stride,
    paired_position_stride,
    NEGATE_PREDICTED: tl.constexpr,
    NEGATE_REFERENCE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    NEGATE_SCALE: tl.constexpr,
    HAS_SEARCH_CUTOFF: tl.constexpr,
    NEGATE_SEARCH_CUTOFF: tl.constexpr,
    STORE_RANKS: tl.constexpr,
    BLOCK_POSITIONS: tl.constexpr,
    program_start=None,
):
    local_row = paged_program_id(program_start)
    source_row = local_row + tl.cast(row_start, tl.int64)
    size = tl.cast(size, tl.int64)
    predicted_position_stride = tl.cast(predicted_position_stride, tl.int64)
    predicted_channel_stride = tl.cast(predicted_channel_stride, tl.int64)
    reference_position_stride = tl.cast(reference_position_stride, tl.int64)
    reference_channel_stride = tl.cast(reference_channel_stride, tl.int64)
    paired_position_stride = tl.cast(paired_position_stride, tl.int64)

    predicted_row_offset = row_offset(source_row, batch_shape, predicted_batch_strides)
    reference_row_offset = row_offset(source_row, batch_shape, reference_batch_strides)
    paired_row_offset = row_offset(source_row, batch_shape, paired_batch_strides)

    if HAS_SCALE:
        scale_value = tl.load(scale_input_ptr + row_offset(source_row, batch_shape, scale_batch_strides))
        if NEGATE_SCALE:
            scale_value = negate_float_bits(scale_value)
        tl.store(scale_ptr + local_row, scale_value)
    if HAS_SEARCH_CUTOFF:
        search_cutoff_value = tl.load(
            search_cutoff_input_ptr + row_offset(source_row, batch_shape, search_cutoff_batch_strides)
        )
        if NEGATE_SEARCH_CUTOFF:
            search_cutoff_value = negate_float_bits(search_cutoff_value)
        tl.store(search_cutoff_ptr + local_row, search_cutoff_value)

    # Match masked_fill(unpaired, 0) followed by subtracting position 0.
    first_paired = tl.load(paired_ptr + paired_row_offset).to(tl.int1)
    sx0 = tl.load(predicted_ptr + predicted_row_offset, first_paired, 0.0)
    sy0 = tl.load(predicted_ptr + predicted_row_offset + predicted_channel_stride, first_paired, 0.0)
    sz0 = tl.load(predicted_ptr + predicted_row_offset + 2 * predicted_channel_stride, first_paired, 0.0)
    tx0 = tl.load(reference_ptr + reference_row_offset, first_paired, 0.0)
    ty0 = tl.load(reference_ptr + reference_row_offset + reference_channel_stride, first_paired, 0.0)
    tz0 = tl.load(reference_ptr + reference_row_offset + 2 * reference_channel_stride, first_paired, 0.0)
    if NEGATE_PREDICTED:
        sx0 = tl.where(first_paired, negate_float_bits(sx0), 0.0)
        sy0 = tl.where(first_paired, negate_float_bits(sy0), 0.0)
        sz0 = tl.where(first_paired, negate_float_bits(sz0), 0.0)
    if NEGATE_REFERENCE:
        tx0 = tl.where(first_paired, negate_float_bits(tx0), 0.0)
        ty0 = tl.where(first_paired, negate_float_bits(ty0), 0.0)
        tz0 = tl.where(first_paired, negate_float_bits(tz0), 0.0)

    available = tl.full((), 0, tl.int64)
    extent = tl.full((), 0.0, tl.float64)
    lane = tl.arange(0, BLOCK_POSITIONS)
    coordinates_row_offset = local_row * (6 * size)

    for start in range(0, size, BLOCK_POSITIONS):
        position = start + lane
        active = position < size
        paired_lane = tl.load(
            paired_ptr + paired_row_offset + position * paired_position_stride,
            active,
            False,
        ).to(tl.int1)
        predicted_offset = predicted_row_offset + position * predicted_position_stride
        reference_offset = reference_row_offset + position * reference_position_stride

        sx = tl.load(predicted_ptr + predicted_offset, paired_lane, 0.0)
        sy = tl.load(predicted_ptr + predicted_offset + predicted_channel_stride, paired_lane, 0.0)
        sz = tl.load(predicted_ptr + predicted_offset + 2 * predicted_channel_stride, paired_lane, 0.0)
        tx = tl.load(reference_ptr + reference_offset, paired_lane, 0.0)
        ty = tl.load(reference_ptr + reference_offset + reference_channel_stride, paired_lane, 0.0)
        tz = tl.load(reference_ptr + reference_offset + 2 * reference_channel_stride, paired_lane, 0.0)
        if NEGATE_PREDICTED:
            sx = tl.where(paired_lane, negate_float_bits(sx), 0.0)
            sy = tl.where(paired_lane, negate_float_bits(sy), 0.0)
            sz = tl.where(paired_lane, negate_float_bits(sz), 0.0)
        if NEGATE_REFERENCE:
            tx = tl.where(paired_lane, negate_float_bits(tx), 0.0)
            ty = tl.where(paired_lane, negate_float_bits(ty), 0.0)
            tz = tl.where(paired_lane, negate_float_bits(tz), 0.0)

        local_extent = maximum_nan(
            maximum_nan(maximum_nan(tl.abs(sx), tl.abs(sy)), tl.abs(sz)),
            maximum_nan(maximum_nan(tl.abs(tx), tl.abs(ty)), tl.abs(tz)),
        )
        tile_extent = tl.reduce(local_extent, 0, maximum_nan)
        extent = maximum_nan(extent, tile_extent)

        rank = available + tl.cumsum(paired_lane.to(tl.int32), 0) - 1
        available += tl.sum(paired_lane.to(tl.int32), 0)

        output_offset = coordinates_row_offset + rank
        tl.store(coordinates_ptr + output_offset, sx - sx0, paired_lane)
        tl.store(coordinates_ptr + output_offset + size, sy - sy0, paired_lane)
        tl.store(coordinates_ptr + output_offset + 2 * size, sz - sz0, paired_lane)
        tl.store(coordinates_ptr + output_offset + 3 * size, tx - tx0, paired_lane)
        tl.store(coordinates_ptr + output_offset + 4 * size, ty - ty0, paired_lane)
        tl.store(coordinates_ptr + output_offset + 5 * size, tz - tz0, paired_lane)
        if STORE_RANKS:
            tl.store(
                ranks_ptr + local_row * size + position,
                tl.where(paired_lane, rank, -1).to(tl.int32),
                active,
            )

    tl.store(available_ptr + local_row, available)
    tl.store(extent_ptr + local_row, extent)


@triton.jit
def _load_points(coordinates_ptr, row, size, position, active):
    offset = tl.cast(row, tl.int64) * (6 * size) + position
    sx = tl.load(coordinates_ptr + offset, active, 0.0)
    sy = tl.load(coordinates_ptr + offset + size, active, 0.0)
    sz = tl.load(coordinates_ptr + offset + 2 * size, active, 0.0)
    tx = tl.load(coordinates_ptr + offset + 3 * size, active, 0.0)
    ty = tl.load(coordinates_ptr + offset + 4 * size, active, 0.0)
    tz = tl.load(coordinates_ptr + offset + 5 * size, active, 0.0)
    return sx, sy, sz, tx, ty, tz


@triton.jit
def _pack_weights(weights, BLOCK_POSITIONS: tl.constexpr):
    bits = tl.where(weights, tl.cast(1, tl.uint32) << (tl.arange(0, BLOCK_POSITIONS) % 32), 0)
    return tl.sum(tl.reshape(bits, (BLOCK_POSITIONS // 32, 32)), 1).to(tl.uint32)


@triton.jit
def _unpack_weights(weights_word, BLOCK_POSITIONS: tl.constexpr):
    expanded = tl.reshape(tl.broadcast_to(weights_word[:, None], (BLOCK_POSITIONS // 32, 32)), (BLOCK_POSITIONS,))
    return ((expanded >> (tl.arange(0, BLOCK_POSITIONS) % 32)) & 1) != 0


@triton.jit
def _fit_covariance_tiled(
    coordinates_ptr,
    weights_ptr,
    row,
    size,
    tiles,
    active_words,
    selected_count,
    sums,
    extent,
    BLOCK_POSITIONS: tl.constexpr,
):
    WORDS_PER_TILE: tl.constexpr = BLOCK_POSITIONS // 32
    sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum = sums
    inv = 1.0 / selected_count.to(tl.float64)
    mx, my, mz = sx_sum * inv, sy_sum * inv, sz_sum * inv
    nx, ny, nz = tx_sum * inv, ty_sum * inv, tz_sum * inv
    # Accumulate across tiles in registers, then reduce once per covariance entry.
    zero = tl.full((BLOCK_POSITIONS,), 0.0, tl.float64)
    hxx, hxy, hxz = zero, zero, zero
    hyx, hyy, hyz = zero, zero, zero
    hzx, hzy, hzz = zero, zero, zero
    row_base = tl.cast(row, tl.int64) * (6 * size)
    for tile in range(tiles):
        word_index = tile * WORDS_PER_TILE + tl.arange(0, WORDS_PER_TILE)
        weights_word = tl.load(weights_ptr + word_index, word_index < active_words, 0).to(tl.uint32)
        if tl.max(weights_word, 0) != 0:
            selected = _unpack_weights(weights_word, BLOCK_POSITIONS)
            offset = row_base + tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
            px = tl.where(selected, tl.load(coordinates_ptr + offset, selected, 0.0) - mx, 0.0)
            py = tl.where(selected, tl.load(coordinates_ptr + offset + size, selected, 0.0) - my, 0.0)
            pz = tl.where(selected, tl.load(coordinates_ptr + offset + 2 * size, selected, 0.0) - mz, 0.0)
            qx = tl.where(selected, tl.load(coordinates_ptr + offset + 3 * size, selected, 0.0) - nx, 0.0)
            hxx += qx * px
            hxy += qx * py
            hxz += qx * pz
            qy = tl.where(selected, tl.load(coordinates_ptr + offset + 4 * size, selected, 0.0) - ny, 0.0)
            hyx += qy * px
            hyy += qy * py
            hyz += qy * pz
            qz = tl.where(selected, tl.load(coordinates_ptr + offset + 5 * size, selected, 0.0) - nz, 0.0)
            hzx += qz * px
            hzy += qz * py
            hzz += qz * pz
    w, x, y, z, rotation_error, separation_gap, rotation_sensitive = _optimal_quaternion(
        tl.sum(hxx, 0),
        tl.sum(hxy, 0),
        tl.sum(hxz, 0),
        tl.sum(hyx, 0),
        tl.sum(hyy, 0),
        tl.sum(hyz, 0),
        tl.sum(hzx, 0),
        tl.sum(hzy, 0),
        tl.sum(hzz, 0),
    )
    raw = (mx, my, mz, nx, ny, nz, w, x, y, z, rotation_error, separation_gap * inv, rotation_sensitive)
    return _rotation_matrix_and_error(raw, extent)


@triton.jit
def _seed_mask_and_sums(
    coordinates_ptr,
    weights_ptr,
    row,
    size,
    start,
    width,
    tiles,
    active_words,
    BLOCK_POSITIONS: tl.constexpr,
):
    WORDS_PER_TILE: tl.constexpr = BLOCK_POSITIONS // 32
    zero = tl.full((), 0.0, tl.float64)
    sx_sum, sy_sum, sz_sum = zero, zero, zero
    tx_sum, ty_sum, tz_sum = zero, zero, zero
    stop = start + width
    for tile in range(tiles):
        position = tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
        word_index = tile * WORDS_PER_TILE + tl.arange(0, WORDS_PER_TILE)
        active_word = word_index < active_words
        tile_start = tl.cast(tile, tl.int64) * BLOCK_POSITIONS
        if (tile_start + BLOCK_POSITIONS > start) & (tile_start < stop):
            initial_weights = (position >= start) & (position < stop)
            tl.store(weights_ptr + word_index, _pack_weights(initial_weights, BLOCK_POSITIONS), active_word)
            sx, sy, sz, tx, ty, tz = _load_points(coordinates_ptr, row, size, position, initial_weights)
            sx_sum += tl.sum(sx, 0)
            sy_sum += tl.sum(sy, 0)
            sz_sum += tl.sum(sz, 0)
            tx_sum += tl.sum(tx, 0)
            ty_sum += tl.sum(ty, 0)
            tz_sum += tl.sum(tz, 0)
        else:
            tl.store(weights_ptr + word_index, 0, active_word)
    return sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum


@triton.jit
def _residuals(points, transform):
    sx, sy, sz, tx, ty, tz = points
    (
        mx,
        my,
        mz,
        nx,
        ny,
        nz,
        r00,
        r01,
        r02,
        r10,
        r11,
        r12,
        r20,
        r21,
        r22,
        error_slope,
        error_intercept,
        _,
        _,
    ) = transform
    px, py, pz = sx - mx, sy - my, sz - mz
    qx, qy, qz = tx - nx, ty - ny, tz - nz
    dx = r00 * px + r01 * py + r02 * pz - qx
    dy = r10 * px + r11 * py + r12 * pz - qy
    dz = r20 * px + r21 * py + r22 * pz - qz
    d2 = dx * dx + dy * dy + dz * dz
    centered_span = _max_abs3(px, py, pz) + _max_abs3(qx, qy, qz)
    distance_error = centered_span * error_slope + error_intercept
    return d2, distance_error, centered_span


@triton.jit
def _sum_inlier_pairs(values, inliers, BLOCK_POSITIONS: tl.constexpr):
    # Halve the live centroid state while computing the TM score.
    selected = tl.where(inliers, values, 0.0)
    return tl.sum(tl.reshape(selected, (2, BLOCK_POSITIONS // 2)), 0)


@triton.jit
def _tm_terms(d2, scale, scale_squared, fast_reciprocal):
    if fast_reciprocal:
        finite_nonnegative = (d2 >= 0.0) & (d2 < float("inf"))
        denominator = tl.where(finite_nonnegative, scale_squared + d2, 1.0)
        raw = tl.minimum(scale_squared * _reciprocal_newton_f64(denominator), 1.0)
        terms = tl.where(finite_nonnegative, raw, 0.0)
        term_valid = d2 >= 0.0
    else:
        raw = scale / (scale + d2 / scale)
        term_valid = (raw >= 0.0) & (raw <= 1.0)
        terms = tl.where(term_valid, raw, 0.0)
    return terms, term_valid


@triton.jit(do_not_specialize=("size", "seeds", "width", "iterations", "first_path", "program_start"))
def _gdt_paths(
    coordinates_ptr,
    available_ptr,
    extent_ptr,
    weights_ptr,
    counts_ptr,
    sensitive_ptr,
    size,
    seeds,
    width,
    iterations,
    first_path,
    BLOCK_POSITIONS: tl.constexpr,
    MULTI_WARP: tl.constexpr,
    program_start=None,
):
    local_program = paged_program_id(program_start)
    path = tl.cast(first_path, tl.int64) + local_program
    size = tl.cast(size, tl.int64)
    seeds = tl.cast(seeds, tl.int64)
    seed = path % seeds
    group = path // seeds % 4
    row = path // (4 * seeds)
    available = tl.load(available_ptr + row)
    extent = tl.load(extent_ptr + row)
    has_pairs = available >= width
    within_extent = (extent >= 0.0) & (extent <= 100_000.0)
    if not (has_pairs & within_extent):
        tl.store(counts_ptr + path, 0)
        tl.store(sensitive_ptr + path, has_pairs & ~within_extent)
        return

    last = available - width
    start = tl.where(last >= seeds, seed * last // tl.maximum(seeds - 1, 1), tl.minimum(seed, last))
    gdt_threshold = tl.full((), 1.0, tl.float64) * (1 << (2 * group))
    gdt_factor = 1.0 + tl.sqrt(gdt_threshold)

    best_count = tl.full((), 0, tl.int64)
    sensitive = tl.full((), False, tl.int1)
    continuing = tl.full((), True, tl.int1)
    iteration = 0
    WORDS_PER_TILE: tl.constexpr = BLOCK_POSITIONS // 32
    words = tl.cdiv(size, 32)
    active_words = tl.cdiv(available, 32)
    tiles = tl.cdiv(available, BLOCK_POSITIONS)
    path_weights_ptr = weights_ptr + local_program * words
    selected_count = tl.cast(width, tl.int64)
    sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum = _seed_mask_and_sums(
        coordinates_ptr,
        path_weights_ptr,
        row,
        size,
        start,
        width,
        tiles,
        active_words,
        BLOCK_POSITIONS,
    )

    while continuing & (iteration < iterations):
        if MULTI_WARP:
            tl.debug_barrier()
        transform = _fit_covariance_tiled(
            coordinates_ptr,
            path_weights_ptr,
            row,
            size,
            tiles,
            active_words,
            selected_count,
            (sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum),
            extent,
            BLOCK_POSITIONS,
        )
        sensitive |= transform[18]
        centered_extent = tl.full((), 0.0, tl.float64)
        changed = tl.full((), False, tl.int1)
        population = tl.full((), 0, tl.int64)
        # The next fit needs the six coordinate sums only after the last tile.
        lane_zero = tl.full((BLOCK_POSITIONS,), 0.0, tl.float64)
        sx_acc, sy_acc, sz_acc = lane_zero, lane_zero, lane_zero
        tx_acc, ty_acc, tz_acc = lane_zero, lane_zero, lane_zero
        for tile in range(tiles):
            position = tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
            active = position < available
            points = _load_points(coordinates_ptr, row, size, position, active)
            d2, distance_error, centered_span = _residuals(points, transform)
            centered_extent = tl.maximum(centered_extent, tl.max(tl.where(active, centered_span, 0.0), 0))
            inliers = active & (d2 < gdt_threshold)
            population += tl.sum(inliers.to(tl.int32), 0)
            updated_weights_word = _pack_weights(inliers, BLOCK_POSITIONS)
            sx, sy, sz, tx, ty, tz = points
            sx_acc += tl.where(inliers, sx, 0.0)
            sy_acc += tl.where(inliers, sy, 0.0)
            sz_acc += tl.where(inliers, sz, 0.0)
            tx_acc += tl.where(inliers, tx, 0.0)
            ty_acc += tl.where(inliers, ty, 0.0)
            tz_acc += tl.where(inliers, tz, 0.0)
            near = tl.abs(d2 - gdt_threshold) <= distance_error * gdt_factor
            near |= ~(d2 < float("inf")) | ~(distance_error < float("inf"))
            sensitive |= tl.max(active & near, 0) != 0
            word_index = tile * WORDS_PER_TILE + tl.arange(0, WORDS_PER_TILE)
            active_word = word_index < active_words
            previous_weights_word = tl.load(path_weights_ptr + word_index, active_word, 0).to(tl.uint32)
            tl.store(path_weights_ptr + word_index, updated_weights_word, active_word)
            changed |= tl.max(previous_weights_word != updated_weights_word, 0) != 0
        sx_sum, sy_sum, sz_sum = tl.sum(sx_acc, 0), tl.sum(sy_acc, 0), tl.sum(sz_acc, 0)
        tx_sum, ty_sum, tz_sum = tl.sum(tx_acc, 0), tl.sum(ty_acc, 0), tl.sum(tz_acc, 0)
        sensitive |= transform[17] <= 1e-12 * (1.0 + centered_extent * centered_extent)
        best_count = tl.maximum(best_count, population)
        selected_count = population
        continuing = ~sensitive & (best_count < available) & (population >= 3) & changed
        iteration += 1

    tl.store(counts_ptr + path, best_count)
    tl.store(sensitive_ptr + path, sensitive)


@triton.jit
def _fragment(path, available):
    start = path
    width = available
    for shift in tl.static_range(1, 6):
        next_width = tl.maximum(available >> shift, 4) if shift < 5 else 4
        windows = available - width + 1
        advance = (start >= windows) & (next_width < width)
        start = tl.where(advance, start - windows, start)
        width = tl.where(advance, next_width, width)
    return start, width


@triton.jit
def _active_fragment_count(available):
    count = tl.full((), 1, tl.int64)
    width = available
    for shift in tl.static_range(1, 6):
        next_width = tl.maximum(available >> shift, 4) if shift < 5 else 4
        advance = next_width < width
        count += tl.where(advance, available - next_width + 1, 0)
        width = tl.where(advance, next_width, width)
    return count


@triton.jit
def _merge_nearest_three(first, second, third, d2, active, BLOCK_POSITIONS: tl.constexpr):
    # Remove one lane at a time so equal distances retain their multiplicity.
    lane = tl.arange(0, BLOCK_POSITIONS)
    residuals = tl.where(active, d2, float("inf"))
    a, index_a = tl.min(residuals, 0, return_indices=True)
    residuals = tl.where(lane == index_a, float("inf"), residuals)
    b, index_b = tl.min(residuals, 0, return_indices=True)
    c = tl.min(tl.where(lane == index_b, float("inf"), residuals), 0)
    third = tl.minimum(tl.minimum(third, c), tl.minimum(tl.maximum(first, b), tl.maximum(second, a)))
    second = tl.minimum(tl.minimum(second, b), tl.maximum(first, a))
    return tl.minimum(first, a), second, third


@triton.jit(do_not_specialize=("size", "first_path", "wave_paths", "program_start"))
def _tm_paths(
    coordinates_ptr,
    available_ptr,
    extent_ptr,
    scale_ptr,
    search_cutoff_ptr,
    weights_ptr,
    score_ptr,
    sensitive_ptr,
    lower_bound_ptr,
    runner_up_ptr,
    masks_ptr,
    size,
    first_path,
    wave_paths,
    BLOCK_POSITIONS: tl.constexpr,
    RETURN_FIT: tl.constexpr,
    MULTI_WARP: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    size = tl.cast(size, tl.int64)
    wave_paths = tl.cast(wave_paths, tl.int64)
    row = program // wave_paths
    path = tl.cast(first_path, tl.int64) + program % wave_paths
    available = tl.load(available_ptr + row)
    if available < 4:
        return
    start, width = _fragment(path, available)
    if start > available - width:
        return

    extent = tl.load(extent_ptr + row)
    scale = tl.load(scale_ptr + row)
    fast_reciprocal = (scale >= 1e-100) & (scale <= 1e100) & (extent >= 0.0) & (extent <= 1e80)
    scale_squared = tl.where(fast_reciprocal, scale * scale, 1.0)
    search_radius = tl.minimum(tl.maximum(scale, 4.5), 8.0)
    words = tl.cdiv(size, 32)
    WORDS_PER_TILE: tl.constexpr = BLOCK_POSITIONS // 32
    active_words = tl.cdiv(available, 32)
    tiles = tl.cdiv(available, BLOCK_POSITIONS)
    path_weights_ptr = weights_ptr + program * (2 * words)
    current_offset = tl.full((), 0, tl.int64)
    updated_offset = words

    best_score = tl.full((), -1.0, tl.float64)
    if RETURN_FIT:
        search_cutoff = tl.load(search_cutoff_ptr + row)
        scoring_threshold = search_cutoff * search_cutoff
        scoring_factor = 1.0 + 2.0 * search_cutoff
        best_mask_ptr = masks_ptr + program * words
        best_error = tl.full((), 0.0, tl.float64)
        runner_up = tl.full((), -1.0, tl.float64)
        for first_word in range(0, active_words, BLOCK_POSITIONS):
            word_index = first_word + tl.arange(0, BLOCK_POSITIONS)
            tl.store(best_mask_ptr + word_index, 0, word_index < active_words)

    continuing = tl.full((), True, tl.int1)
    sensitive = tl.full((), False, tl.int1)
    step = 0
    selected_count = width
    sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum = _seed_mask_and_sums(
        coordinates_ptr,
        path_weights_ptr,
        row,
        size,
        start,
        width,
        tiles,
        active_words,
        BLOCK_POSITIONS,
    )

    while continuing & (step < 21):
        if MULTI_WARP:
            tl.debug_barrier()
        transform = _fit_covariance_tiled(
            coordinates_ptr,
            path_weights_ptr + current_offset,
            row,
            size,
            tiles,
            active_words,
            selected_count,
            (sx_sum, sy_sum, sz_sum, tx_sum, ty_sum, tz_sum),
            extent,
            BLOCK_POSITIONS,
        )
        sensitive |= transform[18]
        spans = tl.full((BLOCK_POSITIONS,), 0.0, tl.float64)
        step_radius = search_radius + tl.where(step == 0, -1.0, 1.0)
        threshold = step_radius * step_radius
        population = tl.full((), 0, tl.int64)
        score = tl.full((), 0.0, tl.float64)
        radius_sensitive = tl.full((), False, tl.int1)
        radius_changes = tl.full((WORDS_PER_TILE,), False, tl.int1)
        zero = tl.full((), 0.0, tl.float64)
        lane_zero = tl.full((BLOCK_POSITIONS // 2,), 0.0, tl.float64)
        sx_acc, sy_acc, sz_acc = lane_zero, lane_zero, lane_zero
        tx_acc, ty_acc, tz_acc = lane_zero, lane_zero, lane_zero
        if RETURN_FIT:
            error = tl.full((), 0.0, tl.float64)
            differences = tl.full((WORDS_PER_TILE,), False, tl.int1)

        for tile in range(tiles):
            position = tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
            active = position < available
            points = _load_points(coordinates_ptr, row, size, position, active)
            d2, distance_error, centered_span = _residuals(points, transform)
            spans = tl.maximum(spans, tl.where(active, centered_span, 0.0))
            inliers = active & (d2 < threshold)
            population += tl.sum(inliers.to(tl.int32), 0)
            updated_weights_word = _pack_weights(inliers, BLOCK_POSITIONS)
            sx, sy, sz, tx, ty, tz = points
            sx_acc += _sum_inlier_pairs(sx, inliers, BLOCK_POSITIONS)
            sy_acc += _sum_inlier_pairs(sy, inliers, BLOCK_POSITIONS)
            sz_acc += _sum_inlier_pairs(sz, inliers, BLOCK_POSITIONS)
            tx_acc += _sum_inlier_pairs(tx, inliers, BLOCK_POSITIONS)
            ty_acc += _sum_inlier_pairs(ty, inliers, BLOCK_POSITIONS)
            tz_acc += _sum_inlier_pairs(tz, inliers, BLOCK_POSITIONS)
            terms, term_valid = _tm_terms(d2, scale, scale_squared, fast_reciprocal)
            near = ~(d2 < float("inf")) | ~(distance_error < float("inf")) | ~term_valid
            if RETURN_FIT:
                scoring = active & (d2 <= scoring_threshold)
                near |= tl.abs(d2 - scoring_threshold) <= distance_error * scoring_factor
                score += _sum_where(terms, scoring)
                error += _sum_where(distance_error, scoring)
            else:
                score += _sum_where(terms, active)
            sensitive |= tl.max(active & near, 0) != 0

            near_radius = tl.abs(d2 - threshold) <= distance_error * (1.0 + step_radius)
            radius_sensitive |= tl.max(active & near_radius, 0) != 0
            word_index = tile * WORDS_PER_TILE + tl.arange(0, WORDS_PER_TILE)
            active_word = word_index < active_words
            previous_weights_word = tl.load(
                path_weights_ptr + current_offset + word_index,
                active_word,
                0,
            ).to(tl.uint32)
            tl.store(path_weights_ptr + updated_offset + word_index, updated_weights_word, active_word)
            radius_changes |= previous_weights_word != updated_weights_word
            if RETURN_FIT:
                best_weights_word = tl.load(best_mask_ptr + word_index, active_word, 0).to(tl.uint32)
                differences |= previous_weights_word != best_weights_word

        sx_sum, sy_sum, sz_sum = tl.sum(sx_acc, 0), tl.sum(sy_acc, 0), tl.sum(sz_acc, 0)
        tx_sum, ty_sum, tz_sum = tl.sum(tx_acc, 0), tl.sum(ty_acc, 0), tl.sum(tz_acc, 0)
        centered_extent = tl.max(spans, 0)
        sensitive |= transform[17] <= 1e-12 * (1.0 + centered_extent * centered_extent)
        if RETURN_FIT:
            error = error / scale + 1e-12 * available
            improved = score > best_score
            if improved:
                runner_up = tl.maximum(runner_up, best_score + best_error)
                best_error = error
            elif tl.max(differences, 0) != 0:
                runner_up = tl.maximum(runner_up, score + error)
        best_score = tl.maximum(best_score, score)

        if population >= 3:
            sensitive |= radius_sensitive
            changed = tl.max(radius_changes, 0) != 0
            selected_count = population
            if RETURN_FIT:
                if improved:
                    for first_word in range(0, active_words, BLOCK_POSITIONS):
                        word_index = first_word + tl.arange(0, BLOCK_POSITIONS)
                        active_word = word_index < active_words
                        previous_weights_word = tl.load(
                            path_weights_ptr + current_offset + word_index,
                            active_word,
                            0,
                        ).to(tl.uint32)
                        tl.store(best_mask_ptr + word_index, previous_weights_word, active_word)
        else:
            first_d2 = tl.full((), float("inf"), tl.float64)
            second_d2 = tl.full((), float("inf"), tl.float64)
            third_d2 = tl.full((), float("inf"), tl.float64)
            for tile in range(tiles):
                position = tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
                active = position < available
                points = _load_points(coordinates_ptr, row, size, position, active)
                d2, _, _ = _residuals(points, transform)
                first_d2, second_d2, third_d2 = _merge_nearest_three(
                    first_d2,
                    second_d2,
                    third_d2,
                    d2,
                    active,
                    BLOCK_POSITIONS,
                )
            refined_radius = (
                step_radius + tl.maximum(tl.floor((tl.sqrt(third_d2) - step_radius) * 2.0) + 1.0, 0.0) * 0.5
            )
            threshold = refined_radius * refined_radius
            preceding_threshold = (refined_radius - 0.5) * (refined_radius - 0.5)
            changed = tl.full((), False, tl.int1)
            selected_count = tl.full((), 0, tl.int64)
            sx_sum, sy_sum, sz_sum = zero, zero, zero
            tx_sum, ty_sum, tz_sum = zero, zero, zero
            for tile in range(tiles):
                position = tl.cast(tile, tl.int64) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
                active = position < available
                points = _load_points(coordinates_ptr, row, size, position, active)
                d2, distance_error, _ = _residuals(points, transform)
                near = tl.abs(d2 - threshold) <= distance_error * (1.0 + refined_radius)
                near |= (refined_radius > step_radius) & (
                    tl.abs(d2 - preceding_threshold) <= distance_error * (1.0 + refined_radius)
                )
                sensitive |= tl.max(active & near, 0) != 0
                updated_weights = active & (d2 < threshold)
                selected_count += tl.sum(updated_weights.to(tl.int32), 0)
                sx, sy, sz, tx, ty, tz = points
                sx_sum += _sum_where(sx, updated_weights)
                sy_sum += _sum_where(sy, updated_weights)
                sz_sum += _sum_where(sz, updated_weights)
                tx_sum += _sum_where(tx, updated_weights)
                ty_sum += _sum_where(ty, updated_weights)
                tz_sum += _sum_where(tz, updated_weights)
                word_index = tile * WORDS_PER_TILE + tl.arange(0, WORDS_PER_TILE)
                active_word = word_index < active_words
                previous_weights_word = tl.load(
                    path_weights_ptr + current_offset + word_index,
                    active_word,
                    0,
                ).to(tl.uint32)
                updated_weights_word = _pack_weights(updated_weights, BLOCK_POSITIONS)
                tl.store(path_weights_ptr + updated_offset + word_index, updated_weights_word, active_word)
                if RETURN_FIT:
                    if improved:
                        tl.store(best_mask_ptr + word_index, previous_weights_word, active_word)
                changed |= tl.max(previous_weights_word != updated_weights_word, 0) != 0

        current_offset, updated_offset = updated_offset, current_offset
        continuing = ~sensitive & ((step == 0) | changed)
        step += 1

    tl.store(score_ptr + program, best_score)
    tl.store(sensitive_ptr + program, sensitive)
    if RETURN_FIT:
        tl.store(lower_bound_ptr + program, best_score - best_error)
        tl.store(runner_up_ptr + program, runner_up)


@triton.jit(do_not_specialize=("first_path", "wave_paths", "is_last", "program_start"))
def _finalize_tm_search(
    available_ptr,
    score_ptr,
    path_sensitive_ptr,
    output_ptr,
    sensitive_ptr,
    first_path,
    wave_paths,
    is_last,
    BLOCK_ITEMS: tl.constexpr,
    program_start=None,
):
    row = paged_program_id(program_start)
    available = tl.load(available_ptr + row)
    if available < 4:
        if is_last != 0:
            tl.store(output_ptr + row, -1.0)
            tl.store(sensitive_ptr + row, True)
        return

    first_path = tl.cast(first_path, tl.int64)
    wave_paths = tl.cast(wave_paths, tl.int64)
    row_paths = _active_fragment_count(available)
    wave_limit = tl.minimum(wave_paths, tl.maximum(row_paths - first_path, 0))
    row_base = row * wave_paths

    if first_path == 0:
        best_score = tl.full((), -1.0, tl.float64)
        row_sensitive = tl.full((), False, tl.int1)
    else:
        best_score = tl.load(output_ptr + row)
        row_sensitive = tl.load(sensitive_ptr + row).to(tl.int1)

    lane = tl.arange(0, BLOCK_ITEMS)
    for start in range(0, wave_limit, BLOCK_ITEMS):
        local_path = start + lane
        active = local_path < wave_limit
        path_score = tl.load(score_ptr + row_base + local_path, active, -1.0)
        path_flag = tl.load(path_sensitive_ptr + row_base + local_path, active, False).to(tl.int1)
        best_score = tl.maximum(best_score, tl.max(path_score, 0))
        row_sensitive |= tl.max(active & path_flag, 0) != 0

    tl.store(output_ptr + row, best_score)
    tl.store(sensitive_ptr + row, row_sensitive)


@triton.jit(do_not_specialize=("size", "first_path", "wave_paths", "words", "is_last", "program_start"))
def _finalize_tm_fit(
    available_ptr,
    ranks_ptr,
    score_ptr,
    path_sensitive_ptr,
    lower_bound_ptr,
    runner_up_ptr,
    masks_ptr,
    state_scalars_ptr,
    state_flags_ptr,
    state_masks_ptr,
    weights_ptr,
    sensitive_ptr,
    size,
    first_path,
    wave_paths,
    words,
    is_last,
    BLOCK_ITEMS: tl.constexpr,
    program_start=None,
):
    row = paged_program_id(program_start)
    size = tl.cast(size, tl.int64)
    lane = tl.arange(0, BLOCK_ITEMS)
    available = tl.load(available_ptr + row)
    if available < 4:
        if is_last != 0:
            tl.store(sensitive_ptr + row, True)
            for start in range(0, size, BLOCK_ITEMS):
                position = start + lane
                tl.store(weights_ptr + row * size + position, False, position < size)
        return

    first_path = tl.cast(first_path, tl.int64)
    wave_paths = tl.cast(wave_paths, tl.int64)
    words = tl.cast(words, tl.int64)
    row_paths = _active_fragment_count(available)
    active_words = tl.cdiv(available, 32)
    wave_limit = tl.minimum(wave_paths, tl.maximum(row_paths - first_path, 0))
    row_base = row * wave_paths

    scalar_base = state_scalars_ptr + row * 5
    best_mask_state_ptr = state_masks_ptr + (row * 2) * words
    top_mask_state_ptr = state_masks_ptr + (row * 2 + 1) * words

    if first_path == 0:
        best_score = tl.full((), -float("inf"), tl.float64)
        best_lower = tl.full((), float("inf"), tl.float64)
        top_upper = tl.full((), -float("inf"), tl.float64)
        second_upper = tl.full((), -float("inf"), tl.float64)
        max_runner = tl.full((), -float("inf"), tl.float64)
        row_sensitive = tl.full((), False, tl.int1)
        has_second = tl.full((), False, tl.int1)
    else:
        best_score = tl.load(scalar_base)
        best_lower = tl.load(scalar_base + 1)
        top_upper = tl.load(scalar_base + 2)
        second_upper = tl.load(scalar_base + 3)
        max_runner = tl.load(scalar_base + 4)
        flags = tl.load(state_flags_ptr + row).to(tl.int32)
        row_sensitive = (flags & 1) != 0
        has_second = (flags & 2) != 0

    if wave_limit > 0:
        wave_best_score = tl.full((), -float("inf"), tl.float64)
        wave_best_index = tl.full((), 0, tl.int64)
        wave_top_upper = tl.full((), -float("inf"), tl.float64)
        wave_top_index = tl.full((), 0, tl.int64)

        for start in range(0, wave_limit, BLOCK_ITEMS):
            local_path = start + lane
            active = local_path < wave_limit
            path_score = tl.load(score_ptr + row_base + local_path, active, -float("inf"))
            path_lower = tl.load(lower_bound_ptr + row_base + local_path, active, float("inf"))
            path_runner = tl.load(runner_up_ptr + row_base + local_path, active, -float("inf"))
            path_flag = tl.load(path_sensitive_ptr + row_base + local_path, active, False).to(tl.int1)
            path_upper = 2.0 * path_score - path_lower

            tile_best = tl.max(path_score, 0)
            tile_best_index = tl.min(tl.where(active & (path_score == tile_best), local_path, wave_limit), 0)
            best_improved = tile_best > wave_best_score
            wave_best_index = tl.where(best_improved, tile_best_index, wave_best_index)
            wave_best_score = tl.where(best_improved, tile_best, wave_best_score)

            tile_top = tl.max(path_upper, 0)
            tile_top_index = tl.min(tl.where(active & (path_upper == tile_top), local_path, wave_limit), 0)
            top_improved = tile_top > wave_top_upper
            wave_top_index = tl.where(top_improved, tile_top_index, wave_top_index)
            wave_top_upper = tl.where(top_improved, tile_top, wave_top_upper)

            max_runner = tl.maximum(max_runner, tl.max(path_runner, 0))
            row_sensitive |= tl.max(active & path_flag, 0) != 0

        if (first_path == 0) | (wave_best_score > best_score):
            best_score = wave_best_score
            best_lower = tl.load(lower_bound_ptr + row_base + wave_best_index)
            wave_best_mask_ptr = masks_ptr + (row_base + wave_best_index) * words
            for word_start in range(0, active_words, BLOCK_ITEMS):
                word_offset = word_start + lane
                word_active = word_offset < active_words
                tl.store(
                    best_mask_state_ptr + word_offset,
                    tl.load(wave_best_mask_ptr + word_offset, word_active, 0),
                    word_active,
                )

        if (first_path == 0) | (wave_top_upper > top_upper):
            wave_top_mask_ptr = masks_ptr + (row_base + wave_top_index) * words
            if first_path > 0:
                old_differs = tl.full((), False, tl.int1)
                for word_start in range(0, active_words, BLOCK_ITEMS):
                    word_offset = word_start + lane
                    word_active = word_offset < active_words
                    old_word = tl.load(top_mask_state_ptr + word_offset, word_active, 0).to(tl.uint32)
                    new_word = tl.load(wave_top_mask_ptr + word_offset, word_active, 0).to(tl.uint32)
                    old_differs |= tl.max(word_active & (old_word != new_word), 0) != 0
                if old_differs:
                    second_upper = tl.where(has_second, tl.maximum(second_upper, top_upper), top_upper)
                    has_second = tl.full((), True, tl.int1)
            top_upper = wave_top_upper
            for word_start in range(0, active_words, BLOCK_ITEMS):
                word_offset = word_start + lane
                word_active = word_offset < active_words
                tl.store(
                    top_mask_state_ptr + word_offset,
                    tl.load(wave_top_mask_ptr + word_offset, word_active, 0),
                    word_active,
                )

        tl.debug_barrier()

        for start in range(0, wave_limit, BLOCK_ITEMS):
            local_path = start + lane
            active = local_path < wave_limit
            path_score = tl.load(score_ptr + row_base + local_path, active, -float("inf"))
            path_lower = tl.load(lower_bound_ptr + row_base + local_path, active, float("inf"))
            path_upper = 2.0 * path_score - path_lower
            above_second = (~has_second) | (path_upper > second_upper)
            above_lower = (is_last == 0) | (path_upper >= best_lower)
            candidate_competing = active & above_second & above_lower
            if tl.max(candidate_competing, 0) != 0:
                mask_different = tl.full((BLOCK_ITEMS,), False, tl.int1)
                candidate_mask_base = masks_ptr + (row_base + local_path) * words
                for word_offset in range(active_words):
                    top_word = tl.load(top_mask_state_ptr + word_offset).to(tl.uint32)
                    candidate_word = tl.load(
                        candidate_mask_base + word_offset,
                        candidate_competing,
                        top_word,
                    ).to(tl.uint32)
                    mask_different |= candidate_word != top_word
                found = candidate_competing & mask_different
                if tl.max(found, 0) != 0:
                    tile_second = tl.max(tl.where(found, path_upper, -float("inf")), 0)
                    second_upper = tl.where(has_second, tl.maximum(second_upper, tile_second), tile_second)
                    has_second = tl.full((), True, tl.int1)

    if is_last == 0:
        tl.store(scalar_base, best_score)
        tl.store(scalar_base + 1, best_lower)
        tl.store(scalar_base + 2, top_upper)
        tl.store(scalar_base + 3, second_upper)
        tl.store(scalar_base + 4, max_runner)
        tl.store(state_flags_ptr + row, row_sensitive.to(tl.int8) | (has_second.to(tl.int8) << 1))
    else:
        tl.debug_barrier()
        top_differs_from_best = tl.full((), False, tl.int1)
        for word_start in range(0, active_words, BLOCK_ITEMS):
            word_offset = word_start + lane
            word_active = word_offset < active_words
            best_word = tl.load(best_mask_state_ptr + word_offset, word_active, 0).to(tl.uint32)
            top_word = tl.load(top_mask_state_ptr + word_offset, word_active, 0).to(tl.uint32)
            top_differs_from_best |= tl.max(word_active & (best_word != top_word), 0) != 0
        has_competing = top_differs_from_best | has_second
        competing_upper = tl.where(top_differs_from_best, top_upper, second_upper)
        final_sensitive = row_sensitive | (max_runner >= best_lower) | (has_competing & (competing_upper >= best_lower))
        tl.store(sensitive_ptr + row, final_sensitive)
        for start in range(0, size, BLOCK_ITEMS):
            position = start + lane
            active = position < size
            rank = tl.load(ranks_ptr + row * size + position, active, -1).to(tl.int64)
            paired_lane = active & (rank >= 0)
            weights_word = tl.load(best_mask_state_ptr + (rank >> 5), paired_lane, 0).to(tl.uint32)
            selected = ((weights_word >> (rank & 31)) & 1) != 0
            tl.store(weights_ptr + row * size + position, paired_lane & selected, active)
