-- Every operation refers to the same cluster and log incarnation.
local stream, lease, meta, pending, _, _, leader = unpack(KEYS)
local op, history, token = ARGV[1], ARGV[2], ARGV[3]
-- Only the first replica may bootstrap a completely empty namespace.
if op == 'open' and redis.call('EXISTS', unpack(KEYS)) == 0 then
    redis.call('XADD', stream, '1-0', 'batch', history, 'bytes', 0)
    redis.call('HSET', meta, 'history', history, 'format', ARGV[4],
        'tail', 1, 'batch', history, 'floor', 1, 'bytes', 0, 'trimmed', 0,
        'interval', ARGV[5], 'time', redis.call('TIME')[1])
    return history
end
local h = redis.call('HMGET', meta, 'history', 'tail', 'batch', 'floor', 'bytes', 'trimmed')
if not h[1] or (op ~= 'open' and h[1] ~= history) then
    return redis.error_reply('missing or replaced history')
end
local tail, floor = tonumber(h[2]), tonumber(h[4])
if redis.call('XLEN', stream) ~= tail - floor + 1 then
    return redis.error_reply('incomplete history')
end
if op == 'open' then
    if redis.call('HGET', meta, 'format') ~= ARGV[4] then
        return redis.error_reply('HA format or store configuration differs')
    end
    return h[1]
end
local owner = redis.call('GET', lease)
if op == 'acquire' then
    if not owner and tonumber(ARGV[5]) >= tail then
        if ARGV[5] ~= h[2] or ARGV[6] ~= h[3] then
            return redis.error_reply('divergent log tail')
        end
        -- All staged chunks belong to a previous term and are now fenced.
        redis.call('UNLINK', pending)
        redis.call('SET', lease, token, 'PX', ARGV[4])
        redis.call('SET', leader, ARGV[7], 'PX', ARGV[4])
        owner = token
    end
    return {owner or '', floor, tail, h[5] - h[6], redis.call('HGET', meta, 'snapshot') or 0}
end
if owner ~= token then return redis.error_reply('lease lost') end
if op == 'release' then return redis.call('DEL', lease, leader) end
if op == 'renew' or tail % 128 == 0 then
    -- Keep the older published image's anchor and its complete replay suffix.
    local target = tonumber(redis.call('HGET', meta, 'previous_snapshot') or 1)
    if target > floor then
        local next = math.min(target, floor + 1024)
        -- MINID keeps the anchor. Only its predecessor has been fully trimmed.
        local prev = (next - 1) .. '-0'
        local entry = redis.call('XRANGE', stream, prev, prev)
        h[6] = entry[1][2][4]
        redis.call('XTRIM', stream, 'MINID', next .. '-0')
        redis.call('HSET', meta, 'floor', next, 'trimmed', h[6])
    end
end
if op == 'renew' then
    if redis.call('PEXPIRE', leader, ARGV[4]) == 0 then return redis.error_reply('address lost') end
    redis.call('PEXPIRE', lease, ARGV[4])
    return {tail, h[5] - h[6], redis.call('HGET', meta, 'snapshot') or 0}
end

local prev, batch, payload = tonumber(ARGV[4]), ARGV[5], ARGV[6]
if tail == prev + 1 and h[3] == batch then return 1 end
if tail ~= prev or h[3] ~= ARGV[7] then return redis.error_reply('unexpected predecessor') end
-- Charge a fixed per-entry allowance for small commands as well as their payload.
if h[5] - h[6] >= 16 * redis.call('HGET', meta, 'interval') then return 0 end
local bytes = tonumber(h[5]) + 256 + #payload
redis.call('XADD', stream, (tail + 1) .. '-0', 'batch', batch, 'bytes', bytes,
    'parent', ARGV[7], 'data', payload)
redis.call('HSET', meta, 'tail', tail + 1, 'batch', batch, 'bytes', bytes)
return 1
