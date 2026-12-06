# systemd units used in production

* `tela-rocm.service` — install on the **GPU host**. It runs uvicorn inside the already-running
  ComfyUI container, so the model weights and PyTorch/ROCm stack stay where they are:

  ```bash
  install -m644 tela-rocm.service /etc/systemd/system/
  systemctl daemon-reload && systemctl enable --now tela-rocm
  ```

  Edit `HIP_VISIBLE_DEVICES` / the container name / the checkout path inside the unit if yours differ.

  **The `ExecStartPre` / `ExecStop` hooks are not optional.** `docker exec` is only a client on the
  host: `systemctl stop` kills that client, while the uvicorn process inside the container survives
  and keeps holding `:8032`. The next start then dies with `address already in use` and the unit
  loops in `activating (auto-restart)` (observed: restart counter 15). The hooks `pkill` the server
  inside the container on both edges so stop/start is idempotent.

* `tela-tunnel.service` — install on the **gateway host** when the container port is not published.
  It forwards `127.0.0.1:8032` to the container's bridge address:

  ```bash
  install -m644 tela-tunnel.service /etc/systemd/system/
  systemctl daemon-reload && systemctl enable --now tela-tunnel
  ```

Both use `Restart=always`; the tunnel re-establishes after the GPU host reboots, and the service unit
comes back with docker.
