"""MP4 에서 소리를 지운다. 영상은 다시 인코딩하지 않으므로 화질·프레임이 그대로다 (ffmpeg 없이).

방법:
  1) 소리 트랙(hdlr = 'soun')의 샘플 표(stco/co64, stsc, stsz)로 mdat 안 소리 데이터의 위치를 구해 0 으로 덮는다
     → 파일 안에 소리 데이터가 남지 않는다.
  2) 소리 트랙 상자(trak)의 이름을 'free' 로 바꾸고 내용을 0 으로 덮는다 → 재생기는 이 상자를 건너뛴다.
  상자 크기를 바꾸지 않으므로 영상 데이터의 위치(오프셋)가 그대로이고, 영상 바이트는 한 바이트도 바뀌지 않는다.
  소리 범위가 영상 범위와 겹치면 아무것도 쓰지 않고 멈춘다.

  python tools/strip_audio.py <입력.mp4> <출력.mp4>
  python tools/strip_audio.py data/videos/R1_s1_home_front.mp4 --inplace
"""
import sys
import shutil
import struct
import argparse
from pathlib import Path

CONTAINERS = {"moov", "trak", "mdia", "minf", "stbl", "edts", "dinf", "udta"}


def boxes(f, start, end):
    """[start, end) 안의 상자들: (type, box 시작, payload 시작, box 끝)."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, typ = struct.unpack(">I4s", f.read(8))
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            raise SystemExit(f"상자 크기가 이상함 @{pos}")
        yield typ.decode("latin1"), pos, pos + hdr, pos + size
        pos += size


def child(f, parent, name):
    for b in boxes(f, parent[2], parent[3]):
        if b[0] == name:
            return b
    return None


def full_payload(f, box):
    f.seek(box[2])
    return f.read(box[3] - box[2])


def sample_ranges(f, stbl):
    """stbl 의 샘플들이 파일에서 차지하는 (시작, 끝) 바이트 범위 목록."""
    co = child(f, stbl, "stco") or child(f, stbl, "co64")
    stsc, stsz = child(f, stbl, "stsc"), child(f, stbl, "stsz")
    if co is None or stsc is None or stsz is None:
        raise SystemExit("샘플 표(stco/co64, stsc, stsz)를 찾지 못함")
    p = full_payload(f, co)
    n = struct.unpack(">I", p[4:8])[0]
    if co[0] == "stco":
        offsets = list(struct.unpack(f">{n}I", p[8:8 + 4 * n]))
    else:
        offsets = list(struct.unpack(f">{n}Q", p[8:8 + 8 * n]))
    p = full_payload(f, stsc)
    m = struct.unpack(">I", p[4:8])[0]
    runs = [struct.unpack(">III", p[8 + 12 * i:20 + 12 * i]) for i in range(m)]
    p = full_payload(f, stsz)
    ssize, scount = struct.unpack(">II", p[4:12])
    sizes = [ssize] * scount if ssize else list(struct.unpack(f">{scount}I", p[12:12 + 4 * scount]))

    out, si = [], 0
    for ci, off in enumerate(offsets, start=1):
        per = next(r[1] for r in reversed(runs) if r[0] <= ci)
        for _ in range(per):
            if si >= len(sizes):
                break
            out.append((off, off + sizes[si]))
            off += sizes[si]
            si += 1
    if si != len(sizes):
        raise SystemExit(f"샘플 수가 맞지 않음 ({si} / {len(sizes)})")
    return out


def tracks(f):
    f.seek(0, 2)
    end = f.tell()
    moov = next((b for b in boxes(f, 0, end) if b[0] == "moov"), None)
    if moov is None:
        raise SystemExit("moov 상자가 없음")
    out = []
    for trak in boxes(f, moov[2], moov[3]):
        if trak[0] != "trak":
            continue
        mdia = child(f, trak, "mdia")
        hdlr = child(f, mdia, "hdlr")
        f.seek(hdlr[2] + 8)
        kind = f.read(4).decode("latin1")
        stbl = child(f, child(f, mdia, "minf"), "stbl")
        out.append((kind, trak, sample_ranges(f, stbl)))
    return out


def strip(path):
    with open(path, "r+b") as f:
        tr = tracks(f)
        audio = [t for t in tr if t[0] == "soun"]
        if not audio:
            print(f"{path.name}: 소리 트랙 없음 (그대로)")
            return 0
        other = sorted(r for t in tr if t[0] != "soun" for r in t[2])
        a_ranges = sorted(r for t in audio for r in t[2])
        # 겹침 검사 (정렬 후 두 목록을 함께 훑음)
        j = 0
        for a0, a1 in a_ranges:
            while j < len(other) and other[j][1] <= a0:
                j += 1
            if j < len(other) and other[j][0] < a1:
                raise SystemExit(f"소리와 영상 데이터가 겹침 @{a0} → 중단")
        zeroed = 0
        for a0, a1 in a_ranges:
            f.seek(a0)
            f.write(b"\0" * (a1 - a0))
            zeroed += a1 - a0
        for _, trak, _ in audio:
            f.seek(trak[1] + 4)
            f.write(b"free")
            f.seek(trak[2])
            f.write(b"\0" * (trak[3] - trak[2]))
    print(f"{path.name}: 소리 트랙 {len(audio)}개 제거, 소리 데이터 {zeroed / 1e6:.2f} MB 를 0 으로 덮음")
    return zeroed


def main():
    ap = argparse.ArgumentParser(description="MP4 에서 소리 지우기 (영상은 그대로)")
    ap.add_argument("src")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--inplace", action="store_true", help="입력 파일을 직접 고침")
    a = ap.parse_args()
    src = Path(a.src)
    if a.inplace:
        dst = src
    elif a.dst:
        dst = Path(a.dst)
        shutil.copyfile(src, dst)
    else:
        raise SystemExit("출력 경로를 주거나 --inplace")
    strip(dst)
    with open(dst, "rb") as f:
        left = [t[0] for t in tracks(f)]
    print(f"  남은 트랙: {left}")


if __name__ == "__main__":
    main()
