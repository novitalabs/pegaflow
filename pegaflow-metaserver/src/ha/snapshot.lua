local stream, lease, meta, pending, current, previous = unpack(KEYS)
local op, history, token, id = unpack(ARGV, 1, 4)
-- Resolve the immutable upload ID on each read. A publication can move
-- the image from current to previous while the replica is decoding it.
if op == 'fetch' then
    for _, key in ipairs({current, previous}) do
        if redis.call('HGET', key, 'id') == id then
            return redis.call('HMGET', key, unpack(ARGV, 5))
        end
    end
    return redis.error_reply('snapshot rotated out')
end
if redis.call('GET', lease) ~= token or redis.call('HGET', meta, 'history') ~= history then
    return redis.error_reply('snapshot term ended')
end
if op == 'claim' then
    if redis.call('EXISTS', pending) == 1 then return 0 end
    local seq, batch = ARGV[5], ARGV[6]
    local latest = tonumber(redis.call('HGET', meta, 'snapshot') or 1)
    local bytes = tonumber(redis.call('HGET', meta, 'bytes'))
    local interval = tonumber(redis.call('HGET', meta, 'interval'))
    local full = bytes - redis.call('HGET', meta, 'trimmed') >= 16 * interval
    -- After a long period with no standby the second baseline may need
    -- to be taken at the same cursor before writes can resume.
    if tonumber(seq) < latest or (tonumber(seq) == latest and not full) then return 0 end
    local last = tonumber(redis.call('HGET', meta, 'snapshot_bytes') or 0)
    local elapsed = redis.call('TIME')[1] - redis.call('HGET', meta, 'time')
    if not full and bytes - last < interval and elapsed < 300 then return 0 end
    local anchor = redis.call('XRANGE', stream, seq .. '-0', seq .. '-0')
    if not anchor[1] or anchor[1][2][2] ~= batch then
        return redis.error_reply('invalid snapshot anchor')
    end
    local position = tonumber(anchor[1][2][4])
    -- Let a catching-up replica replay instead of pausing to freeze an old image.
    if not full and bytes - position > interval then return 0 end
    if not full and position - last < interval and elapsed < 300 then return 0 end
    redis.call('HSET', pending, 'id', id, 'seq', seq, 'bytes', position)
elseif redis.call('HGET', pending, 'id') ~= id then
    return redis.error_reply('expired snapshot upload')
elseif op == 'chunk' then
    redis.call('HSET', pending, ARGV[5], ARGV[6])
elseif op == 'publish' then
    if redis.call('HLEN', pending) ~= 3 + tonumber(ARGV[5]) then
        return redis.error_reply('incomplete snapshot')
    end
    local seq, bytes = unpack(redis.call('HMGET', pending, 'seq', 'bytes'))
    redis.call('HSET', pending, 'manifest', ARGV[6])
    if redis.call('EXISTS', current) == 1 then
        local old = redis.call('HGET', meta, 'snapshot')
        redis.call('UNLINK', previous)
        redis.call('RENAME', current, previous)
        -- Keep one more generation of the log, without retaining a third image.
        local extra = redis.call('HGET', meta, 'previous_snapshot') or 1
        redis.call('HSET', meta, 'trim_to', extra, 'previous_snapshot', old)
    end
    redis.call('RENAME', pending, current)
    redis.call('PERSIST', current)
    return redis.call('HSET', meta, 'snapshot', seq, 'snapshot_bytes', bytes,
        'time', redis.call('TIME')[1])
end
return redis.call('EXPIRE', pending, 60)
