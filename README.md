# gpustats

`nvidia-smi` on your GPU hosts, in the terminal, redrawn in place like `watch`. Each host shows
its GPUs (usage and memory gauges colored by how high they are, temperature, power) and the
processes on them.

```sh
uvx --from git+https://github.com/yehogwon/gpustats gpustats
uv tool install git+https://github.com/yehogwon/gpustats   # or install it; uv tool upgrade gpustats to update
uv run gpustats.py                 # or ./gpustats.py; standard library only
uv run gpustats.py --interval 5    # seconds between samples (default 2)
```

Keys: ↑↓ or j/k move, ←→ scroll the process commands (`0` back), `a` add a host, `d` remove it, space collapse it, `q` quit.

Hosts are ssh config names (`gpu1`) or chains (`login>node3` runs `ssh node3` on login). They are
kept in `~/.config/gpustats/hosts.json` (`--hosts` for another file); an edit to it by hand
shows at once.

Each host gets one ssh session that streams a sample every interval and reconnects with
backoff when it drops; a refused login is not retried until restart.
