"""多线程分块断点下载器（支持任意字节区间 [start_byte, end_byte) 并发拉取）。"""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import sys
import time
import urllib.request


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_url(url: str) -> tuple[str, int, bool]:
    last_err = None
    for _ in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                final_url = resp.geturl()
                code = resp.getcode()
                cr = resp.headers.get("Content-Range", "")
                if code == 206 and "/" in cr:
                    total = int(cr.split("/")[-1])
                    return final_url, total, True
                cl = int(resp.headers.get("Content-Length") or 0)
                return final_url, cl, False
        except Exception as ex:
            last_err = ex
            time.sleep(0.5)
    raise RuntimeError(f"探测 URL 失败 {url}: {last_err}")


def download_file(
    url: str,
    dst: str,
    workers: int = 32,
    chunk_size: int = 256 * 1024,
    expected_sha256: str | None = None,
    max_bytes: int | None = None,
    start_byte: int = 0,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if start_byte == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0:
        size_ok = max_bytes is None or os.path.getsize(dst) == max_bytes
        sha_ok = expected_sha256 is None or sha256_file(dst) == expected_sha256
        if size_ok and sha_ok:
            print(f"[skip] 已存在: {dst} ({os.path.getsize(dst) / 1e6:.2f} MB)", flush=True)
            return dst
    print(f"[probe] {url}", flush=True)
    final_url, remote_total, supports_range = probe_url(url)
    if not supports_range and start_byte > 0:
        raise RuntimeError(f"服务端不支持 Range 请求: {url}")

    end_exclusive = min(remote_total, start_byte + max_bytes) if max_bytes else remote_total
    target_len = end_exclusive - start_byte
    if os.path.exists(dst) and os.path.getsize(dst) == target_len:
        if expected_sha256 is None or sha256_file(dst) == expected_sha256:
            print(f"[skip] 已存在: {dst} ({target_len / 1e6:.2f} MB)", flush=True)
            return dst

    print(
        f"  区间: [{start_byte}..{end_exclusive}) = {target_len / 1e6:.2f} MB "
        f"| 线程: {workers} | 块: {chunk_size // 1024}KB",
        flush=True,
    )

    part_path = dst + ".part"
    meta_path = dst + ".part.ranges"
    t0 = time.time()

    if not supports_range or target_len <= chunk_size:
        hdrs = {"User-Agent": "Mozilla/5.0"}
        if supports_range:
            hdrs["Range"] = f"bytes={start_byte}-{end_exclusive - 1}"
        for _ in range(6):
            try:
                req = urllib.request.Request(final_url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=30) as resp, open(part_path, "wb") as f:
                    f.write(resp.read())
                os.replace(part_path, dst)
                print(f"[done] {dst} ({os.path.getsize(dst) / 1e3:.1f} KB, {time.time() - t0:.1f}s)", flush=True)
                return dst
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"单块下载失败: {url}")

    done_ranges: set[tuple[int, int]] = set()
    if os.path.exists(part_path) and os.path.getsize(part_path) == target_len and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            for line in mf:
                if "-" in line:
                    a, b = line.strip().split("-", 1)
                    done_ranges.add((int(a), int(b)))
    else:
        with open(part_path, "wb") as f:
            f.truncate(target_len)
        if os.path.exists(meta_path):
            os.remove(meta_path)

    # local offset [0, target_len)
    ranges = [(s, min(s + chunk_size - 1, target_len - 1)) for s in range(0, target_len, chunk_size)]
    todo = [rg for rg in ranges if rg not in done_ranges]
    done_bytes = sum(e - s + 1 for s, e in ranges if (s, e) in done_ranges)
    start_done = done_bytes
    if done_bytes:
        print(f"  [resume] 已完成 {len(ranges) - len(todo)}/{len(ranges)} 块 ({done_bytes / 1e6:.2f} MB)", flush=True)

    def fetch_one(rg: tuple[int, int]) -> tuple[tuple[int, int], bytes]:
        loc_s, loc_e = rg
        rem_s, rem_e = start_byte + loc_s, start_byte + loc_e
        expected = loc_e - loc_s + 1
        last_err = None
        for attempt in range(15):
            t_req = time.time()
            try:
                req = urllib.request.Request(
                    final_url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={rem_s}-{rem_e}"},
                )
                with urllib.request.urlopen(req, timeout=14) as r:
                    buf = bytearray()
                    while len(buf) < expected:
                        if time.time() - t_req > 28:
                            raise TimeoutError("chunk wall-time > 28s")
                        piece = r.read(min(32768, expected - len(buf)))
                        if not piece:
                            break
                        buf.extend(piece)
                    if len(buf) == expected:
                        return rg, bytes(buf)
                    last_err = RuntimeError(f"short read {len(buf)}/{expected}")
            except Exception as ex:
                last_err = ex
            time.sleep(0.3 * ((attempt % 5) + 1))
        raise RuntimeError(f"块 {rem_s}-{rem_e} 下载失败: {last_err}")

    last_print = time.time()
    with open(part_path, "r+b") as fp, open(meta_path, "a", encoding="utf-8") as mf:
        for round_idx in range(6):
            if not todo:
                break
            cur_workers = max(6, workers // (round_idx + 1))
            failed_next: list[tuple[int, int]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=cur_workers) as ex:
                fut_map = {ex.submit(fetch_one, rg): rg for rg in todo}
                for fut in concurrent.futures.as_completed(fut_map):
                    rg = fut_map[fut]
                    try:
                        _, data = fut.result()
                    except Exception as err:
                        print(f"  [retry-round {round_idx + 1}] 块 {rg[0]}-{rg[1]} 暂败: {err}", flush=True)
                        failed_next.append(rg)
                        continue
                    fp.seek(rg[0])
                    fp.write(data)
                    mf.write(f"{rg[0]}-{rg[1]}\n")
                    done_bytes += len(data)
                    now = time.time()
                    if now - last_print >= 4.0 or done_bytes == target_len:
                        elapsed = max(now - t0, 1e-3)
                        speed = (done_bytes - start_done) / elapsed / 1024
                        print(
                            f"  进度: {done_bytes / 1e6:6.2f}/{target_len / 1e6:.2f} MB "
                            f"({done_bytes * 100 / target_len:5.1f}%) | {speed:6.1f} KB/s",
                            flush=True,
                        )
                        last_print = now
                        mf.flush()
            todo = failed_next
            if todo:
                time.sleep(3.0 * (round_idx + 1))
        if todo:
            raise RuntimeError(f"仍有 {len(todo)} 个分块下载失败: {dst}")

    os.replace(part_path, dst)
    if os.path.exists(meta_path):
        os.remove(meta_path)
    if expected_sha256 and sha256_file(dst) != expected_sha256:
        raise RuntimeError(f"SHA256 校验失败: {dst}")
    print(f"[done] {dst} 用时 {time.time() - t0:.1f}s", flush=True)
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("用法: python scripts/fast_download.py <url> <dst> [workers] [max_bytes] [start_byte]")
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    mb = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "0" else None
    sb = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    download_file(sys.argv[1], sys.argv[2], workers=w, max_bytes=mb, start_byte=sb)
