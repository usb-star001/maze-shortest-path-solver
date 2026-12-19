import os

T01 = bytes(1 if c in b'.SE' else 0 for c in range(256))
MASKS = {}

def gather(x, nlanes):
    nbits = nlanes * 8
    nbytes = nlanes
    stages = ((7, b'\x03\x00'), (14, b'\x0f\x00\x00\x00'),
              (28, b'\xff\x00\x00\x00\x00\x00\x00\x00'),
              (56, b'\xff\xff' + b'\x00' * 14),
              (112, b'\xff' * 4 + b'\x00' * 28),
              (224, b'\xff' * 8 + b'\x00' * 56),
              (448, b'\xff' * 16 + b'\x00' * 112),
              (896, b'\xff' * 32 + b'\x00' * 224),
              (1792, b'\xff' * 64 + b'\x00' * 448),
              (3584, b'\xff' * 128 + b'\x00' * 896),
              (7168, b'\xff' * 256 + b'\x00' * 1792),
              (14336, b'\xff' * 512 + b'\x00' * 3584),
              (28672, b'\xff' * 1024 + b'\x00' * 7168),
              (57344, b'\xff' * 2048 + b'\x00' * 14336),
              (114688, b'\xff' * 4096 + b'\x00' * 28672),
              (229376, b'\xff' * 8192 + b'\x00' * 57344),
              (458752, b'\xff' * 16384 + b'\x00' * 114688),
              (917504, b'\xff' * 32768 + b'\x00' * 229376),
              (1835008, b'\xff' * 65536 + b'\x00' * 458752),
              (3670016, b'\xff' * 131072 + b'\x00' * 917504))
    keep = 2
    for shift, pat in stages:
        if shift >= nbits:
            break
        key = (shift, nbytes)
        m = MASKS.get(key)
        if m is None:
            reps = nbytes // len(pat) + 1
            m = int.from_bytes((pat * reps)[:nbytes], 'little')
            MASKS[key] = m
        x = (x | (x >> shift)) & m
        if keep >= nlanes:
            break
        keep *= 2
    return x

def bit_parse(block, lines):
    R = len(lines); C = len(lines[0]); W = C + 1
    x = int.from_bytes(block.translate(T01), 'little')
    O = gather(x, len(block)) << W
    return O, W, block.find(b'S') + W, block.find(b'E') + W, R, C

def degree_masks(O, W):
    a = (O << 1) & O; b = (O >> 1) & O; c = (O << W) & O; d = (O >> W) & O
    s1 = a ^ b; c1 = a & b
    s2 = c ^ d; c2 = c & d
    ones = s1 ^ s2
    twos = c1 ^ c2 ^ (s1 & s2)
    fours = (c1 & c2) | ((c1 ^ c2) & (s1 & s2))
    return twos & ~ones & ~fours & O

def rebase_solve(O, W, s, e, cap):
    if e < s:
        s, e = e, s
    F = 1 << s; U = O ^ F; d = 0; eb = 1 << e
    since = 0
    while F:
        if F & eb:
            return d
        F = ((F << 1) | (F >> 1) | (F << W) | (F >> W)) & U
        U ^= F; d += 1; since += 1
        if d > cap:
            return None
        if since >= 16:
            since = 0
            if U and F:
                urow = ((U & -U).bit_length() - 1) // W
                frow = ((F & -F).bit_length() - 1) // W
                lorow = urow if urow < frow else frow
                if lorow > 0:
                    shift = lorow * W
                    if e < shift:
                        return d
                    F >>= shift; U >>= shift; O >>= shift
                    e -= shift; eb = 1 << e
    return -1

def rebase_continue(O, W, F, U, d, e, cap):
    eb = 1 << e
    since = 0
    while F:
        if F & eb:
            return d
        F = ((F << 1) | (F >> 1) | (F << W) | (F >> W)) & U
        U ^= F; d += 1; since += 1
        if d > cap:
            return None
        if since >= 16:
            since = 0
            if U and F:
                urow = ((U & -U).bit_length() - 1) // W
                frow = ((F & -F).bit_length() - 1) // W
                lorow = urow if urow < frow else frow
                if lorow > 0:
                    shift = lorow * W
                    if e < shift:
                        return d
                    F >>= shift; U >>= shift; O >>= shift
                    e -= shift; eb = 1 << e
    return -1

def monotone(O, W, s, e):
    sr, sc = divmod(s, W); er, ec = divmod(e, W)
    man = abs(sr - er) + abs(sc - ec)
    F = 1 << s; V = F
    for _ in range(man):
        n = 0
        if er > sr:
            n |= F << W
        elif er < sr:
            n |= F >> W
        if ec > sc:
            n |= F << 1
        elif ec < sc:
            n |= F >> 1
        F = n & O & ~V
        if not F:
            return -1
        V |= F
    return man if (V >> e) & 1 else -1

_CM = {}

def compress_even(x, C):
    m = _CM.get(C)
    if m is None:
        pats = []
        sh = 1; kp = 2; blk = 4
        while blk <= 2 * C:
            pat = (1 << kp) - 1
            msk = 0; pos = 0
            while pos < C:
                msk |= pat << pos; pos += blk
            pats.append((sh, msk))
            sh *= 2; kp *= 2; blk *= 2
        m55 = 0; pos = 0
        while pos < C:
            m55 |= 1 << pos; pos += 2
        m = (m55, pats)
        _CM[C] = m
    m55, pats = m
    x &= m55
    for sh, msk in pats:
        x = (x | (x >> sh)) & msk
    return x

def factored_parse2(O, W, R, C, s, e):
    Hb = C // 2 + 2
    nbytes = (Hb + 7) // 8
    Hb = nbytes * 8
    rowmask = (1 << C) - 1
    brows = []; wrows = []
    B = 64
    for r0 in range(0, R, B):
        chunk = (O >> ((r0 + 1) * W)) & ((1 << (B * W)) - 1)
        for r in range(r0, min(r0 + B, R)):
            rowbits = chunk & rowmask
            chunk >>= W
            ev = compress_even(rowbits, C)
            od = compress_even(rowbits >> 1, C)
            if r % 2 == 0:
                b, w = ev, od
            else:
                b, w = od, ev
            brows.append((b << 1).to_bytes(nbytes, 'little'))
            wrows.append((w << 1).to_bytes(nbytes, 'little'))
    pad = b'\x00' * nbytes
    Ob = int.from_bytes(pad + b''.join(brows), 'little')
    Ow = int.from_bytes(pad + b''.join(wrows), 'little')
    ff = b'\xff' * nbytes; zz = b'\x00' * nbytes
    Me = int.from_bytes((pad + (ff + zz) * (R // 2 + 1))[:(R + 1) * nbytes], 'little')
    Mo = int.from_bytes((pad + (zz + ff) * (R // 2 + 1))[:(R + 1) * nbytes], 'little')
    sr, sc = divmod(s, W); er, ec = divmod(e, W)
    sr -= 1; er -= 1
    sp = (sr + 1) * Hb + sc // 2 + 1
    ep = (er + 1) * Hb + ec // 2 + 1
    return Ob, Ow, Hb, sp, ep, (sr + sc) % 2, (er + ec) % 2, Me, Mo, sr, sc, er, ec

def factored_masks(Ob, Ow, Hb, Me, Mo):
    WR = (Ob & Ow & Me) | (Ob & (Ow >> 1) & Mo)
    WL = (Ob & (Ow << 1) & Me) | (Ob & Ow & Mo)
    WD = Ob & (Ow >> Hb)
    WU = Ob & (Ow << Hb)
    return WR, WL, WD, WU

def expand_w2b(F, Hb, Me, Mo):
    We = F & Me; Wo = F & Mo
    return We | (We << 1) | Wo | (Wo >> 1) | (F << Hb) | (F >> Hb)

def factored_monotone(Ob, Ow, Hb, Me, Mo, sp, ep, spar, epar, sr, sc, er, ec):
    if spar == 1:
        Ob, Ow = Ow, Ob
        Me, Mo = Mo, Me
    WR, WL, WD, WU = factored_masks(Ob, Ow, Hb, Me, Mo)
    man = abs(sr - er) + abs(sc - ec)
    sv = (er > sr) - (er < sr)
    sh = (ec > sc) - (ec < sc)
    WV = WD if sv > 0 else WU
    WH = WR if sh > 0 else WL
    F = 1 << sp; V = F; d = 0; eb = 1 << ep
    if spar == epar:
        EN = None
    else:
        EN = expand_w2b(eb, Hb, Me, Mo) & Ob
    while d < man:
        if EN is None:
            if F & eb:
                return man
        elif F & EN:
            return man
        fv = F & WV; fh = F & WH; fdg = fv | fh
        N = 0
        if sv > 0:
            N |= fv << (2 * Hb)
        elif sv < 0:
            N |= fv >> (2 * Hb)
        if sh > 0:
            N |= fh << 1
        elif sh < 0:
            N |= fh >> 1
        if sv > 0 and sh > 0:
            N |= ((fdg & Me) << Hb) | ((fdg & Mo) << (Hb + 1))
        elif sv > 0 and sh < 0:
            N |= ((fdg & Me) << (Hb - 1)) | ((fdg & Mo) << Hb)
        elif sv < 0 and sh > 0:
            N |= ((fdg & Me) >> Hb) | ((fdg & Mo) >> (Hb - 1))
        elif sv < 0 and sh < 0:
            N |= ((fdg & Me) >> (Hb + 1)) | ((fdg & Mo) >> Hb)
        F = N & Ob & ~V
        if not F:
            return -1
        V |= F; d += 2
    if EN is None:
        return man if F & eb else -1
    return man if F & EN else -1

def contract_v3(block, O, W, s, e, R, C):
    import heapq
    nbits = (R + 2) * W
    g = b'\x00' * W + block.translate(T01) + b'\x00' * (W + 1)
    L = int.from_bytes(g, 'little')
    Wb = W * 8
    dm = ((L << Wb) | ((L >> Wb) << 1) | ((L << 8) << 2) | ((L >> 8) << 3)).to_bytes(nbits, 'little')
    dmi = int.from_bytes(dm, 'little')
    M55 = int.from_bytes(b'\x55' * nbits, 'little')
    M33 = int.from_bytes(b'\x33' * nbits, 'little')
    M0F = int.from_bytes(b'\x0f' * nbits, 'little')
    M02 = int.from_bytes(b'\x02' * nbits, 'little')
    M7F = int.from_bytes(b'\x7f' * nbits, 'little')
    M80 = int.from_bytes(b'\x80' * nbits, 'little')
    pc = dmi - ((dmi >> 1) & M55)
    pc = (pc & M33) + ((pc >> 2) & M33)
    pc = (pc + (pc >> 4)) & M0F
    z = pc ^ M02
    nz = (((z & M7F) + M7F) | z) & M80
    junc = bytearray((L & (nz >> 7)).to_bytes(nbits, 'little'))
    junc[s] = 1; junc[e] = 1
    dm2 = bytearray(dm.translate(bytes(0 if i == 12 else 1 for i in range(256))))
    dm2[s] = 1; dm2[e] = 1
    dm2 = bytes(dm2)
    OFF = [0, -W, W, 0, -1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    BACK = [0, 2, 1, 0, 8, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]
    INF = 1 << 30
    dist = {s: 0}
    h = [(0, s)]
    done = set()
    push = heapq.heappush; pop = heapq.heappop
    dget = dist.get
    find = dm2.find; rfind = dm2.rfind
    while h:
        d, v = pop(h)
        if v == e:
            return d
        if v in done:
            continue
        done.add(v)
        m0 = dm[v]
        for bit, off, back in ((1, -W, 2), (2, W, 1), (4, -1, 8), (8, 1, 4)):
            if not (m0 & bit):
                continue
            u = v + off
            if junc[u]:
                end, steps = u, 1
            else:
                cur = u; steps = 1; bk = back
                while not junc[cur]:
                    if dm[cur] == 12 and ((bk == 4 and dm[cur + 2] == 12) or (bk == 8 and dm[cur - 2] == 12)):
                        if bk == 4:
                            nxt = find(b'\x01', cur)
                            steps += nxt - cur
                            cur = nxt
                        else:
                            nxt = rfind(b'\x01', 0, cur)
                            steps += cur - nxt
                            cur = nxt
                        continue
                    mm = dm[cur] & ~bk
                    cur += OFF[mm]; bk = BACK[mm]; steps += 1
                end = cur
            nd = d + steps
            if nd < dget(end, INF):
                dist[end] = nd; push(h, (nd, end))
    return -1

def bidir_byte2(lines, R, C):
    from array import array
    W = C + 2
    g = bytearray(W * (R + 2))
    for r, ln in enumerate(lines):
        base = (r + 1) * W + 1
        g[base:base + C] = ln.translate(T01)
    flat = b''.join(lines)
    sr, sc = divmod(flat.find(b'S'), C)
    er, ec = divmod(flat.find(b'E'), C)
    s = (sr + 1) * W + sc + 1; e = (er + 1) * W + ec + 1
    da = array('i', [-1]) * len(g); db = array('i', [-1]) * len(g)
    da[s] = 0; db[e] = 0
    fa = [s]; fb = [e]; la = 0; lb = 0; best = -1
    while fa and fb:
        if len(fa) <= len(fb):
            nf = []; la += 1
            for v in fa:
                u = v - W
                if g[u] and da[u] < 0:
                    da[u] = la; nf.append(u)
                    if db[u] >= 0 and (best < 0 or la + db[u] < best): best = la + db[u]
                u = v + W
                if g[u] and da[u] < 0:
                    da[u] = la; nf.append(u)
                    if db[u] >= 0 and (best < 0 or la + db[u] < best): best = la + db[u]
                u = v - 1
                if g[u] and da[u] < 0:
                    da[u] = la; nf.append(u)
                    if db[u] >= 0 and (best < 0 or la + db[u] < best): best = la + db[u]
                u = v + 1
                if g[u] and da[u] < 0:
                    da[u] = la; nf.append(u)
                    if db[u] >= 0 and (best < 0 or la + db[u] < best): best = la + db[u]
            fa = nf
        else:
            nf = []; lb += 1
            for v in fb:
                u = v - W
                if g[u] and db[u] < 0:
                    db[u] = lb; nf.append(u)
                    if da[u] >= 0 and (best < 0 or lb + da[u] < best): best = lb + da[u]
                u = v + W
                if g[u] and db[u] < 0:
                    db[u] = lb; nf.append(u)
                    if da[u] >= 0 and (best < 0 or lb + da[u] < best): best = lb + da[u]
                u = v - 1
                if g[u] and db[u] < 0:
                    db[u] = lb; nf.append(u)
                    if da[u] >= 0 and (best < 0 or lb + da[u] < best): best = lb + da[u]
                u = v + 1
                if g[u] and db[u] < 0:
                    db[u] = lb; nf.append(u)
                    if da[u] >= 0 and (best < 0 or lb + da[u] < best): best = lb + da[u]
            fb = nf
        if best >= 0 and la + lb >= best:
            return best
    return best

def bfs_small(lines, R, C):
    g = b''.join(lines)
    s = g.find(b'S'); e = g.find(b'E')
    dist = [-1] * (R * C)
    dist[s] = 0
    q = [s]; head = 0
    while head < len(q):
        v = q[head]; head += 1
        if v == e:
            return dist[v]
        r, c = divmod(v, C)
        d = dist[v] + 1
        if r > 0:
            u = v - C
            if dist[u] < 0 and g[u] != 35: dist[u] = d; q.append(u)
        if r < R - 1:
            u = v + C
            if dist[u] < 0 and g[u] != 35: dist[u] = d; q.append(u)
        if c > 0:
            u = v - 1
            if dist[u] < 0 and g[u] != 35: dist[u] = d; q.append(u)
        if c < C - 1:
            u = v + 1
            if dist[u] < 0 and g[u] != 35: dist[u] = d; q.append(u)
    return -1

def solve(block):
    lines = block.split(b'\n')
    if lines and lines[-1] == b'':
        lines.pop()
    R = len(lines); C = len(lines[0]); N = R * C
    if N <= 700:
        return bfs_small(lines, R, C)
    walls = block.count(b'#')
    g = b''.join(lines)
    sr, sc = divmod(g.find(b'S'), C)
    er, ec = divmod(g.find(b'E'), C)
    man = abs(sr - er) + abs(sc - ec)
    if walls == 0:
        return man
    O, W, s, e, R, C = bit_parse(block, lines)
    oc = O.bit_count()
    F = 1 << s; U = O ^ F; eb = 1 << e
    for d in range(1, 33):
        F = ((F << 1) | (F >> 1) | (F << W) | (F >> W)) & U
        if not F:
            return -1
        if F & eb:
            return d
        U ^= F
    fcount = F.bit_count()
    vc = oc - U.bit_count()
    if vc <= 120 or fcount <= 2:
        d2c = degree_masks(O, W).bit_count()
        J = oc - d2c
        if J <= 16 or (d2c * 20 >= oc * 17 and (fcount <= 2 or vc <= 120)):
            return contract_v3(block, O, W, s, e, R, C)
    cap = man * 4
    if cap < 3000:
        cap = 3000
    if walls * 20 <= N * 7:
        if N >= 20000:
            Ob, Ow, Hb, sp, ep, spar, epar, Me, Mo, sr2, sc2, er2, ec2 = factored_parse2(O, W, R, C, s, e)
            m = factored_monotone(Ob, Ow, Hb, Me, Mo, sp, ep, spar, epar, sr2, sc2, er2, ec2)
        else:
            m = monotone(O, W, s, e)
        if m >= 0:
            return m
    elif vc <= 1500:
        d2c = degree_masks(O, W).bit_count()
        if d2c * 5 < oc * 2:
            return bidir_byte2(lines, R, C)
    if e < s:
        ans = rebase_solve(O, W, s, e, cap)
    else:
        ans = rebase_continue(O, W, F, U, 32, e, cap)
    if ans is None:
        return contract_v3(block, O, W, s, e, R, C)
    return ans

def solve_safe(block):
    try:
        return solve(block)
    except Exception:
        lines = block.split(b'\n')
        if lines and lines[-1] == b'':
            lines.pop()
        return bfs_small(lines, len(lines), len(lines[0]))

def main():
    idir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    odir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = None
    for n in os.listdir(idir):
        if n.endswith('.in'):
            name = n
            break
    if name is None:
        name = os.listdir(idir)[0]
    with open(os.path.join(idir, name), 'rb') as f:
        data = f.read()
    out = []
    for block in data.rstrip(b'\n').split(b'\n\n'):
        if block:
            out.append(str(solve_safe(block)))
    stem = name[:-3] if name.endswith('.in') else name
    fd = os.open(os.path.join(odir, stem + '.out'),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ('\n'.join(out) + '\n').encode())
    os.fchmod(fd, 0o644)
    os.close(fd)
    os._exit(0)

main()
