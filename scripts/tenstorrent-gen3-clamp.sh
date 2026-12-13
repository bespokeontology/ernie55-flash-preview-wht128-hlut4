#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Persistent Pre-Driver PCIe Gen3 (8.0 GT/s x16) Clamp for passive-riser Tenstorrent Blackhole P150As
# Clamps ONLY 0000:82:00.0 -> 0000:83:00.0 and 0000:40:03.1 -> 0000:42:00.0 while tenstorrent is unbound.
# Leaves 0000:41:00.0 (Gen4 x4) and all 5 AMD Instinct MI50 ports untouched.
set -uo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
LOG="/var/log/tenstorrent-gen3-clamp.log"

clamp_pair() {
    local port="$1"
    local ep="$2"
    [[ -e "/sys/bus/pci/devices/$port" && -e "/sys/bus/pci/devices/$ep" ]] || {
        echo "SKIP $port -> $ep (device not present)"
        return 0
    }
    local ven
    ven=$(tr '[:upper:]' '[:lower:]' < "/sys/bus/pci/devices/$ep/vendor" 2>/dev/null || echo "")
    if [[ "$ven" != "0x1e52" ]]; then
        echo "SKIP $port -> $ep (vendor=$ven != 0x1e52 Tenstorrent)"
        return 0
    fi
    echo "CLAMP $port -> $ep to Gen3 (8.0 GT/s x16)..."
    setpci -s "$port" CAP_EXP+30.w=0003:000f 2>/dev/null || true
    setpci -s "$ep"   CAP_EXP+30.w=0003:000f 2>/dev/null || true
    setpci -s "$port" CAP_EXP+10.w=0020:0020 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        sleep 0.1
        if ! lspci -vv -s "$port" 2>/dev/null | grep -q "Train+"; then
            break
        fi
    done
    sleep 0.2
    for d in "$port" "$ep"; do
        setpci -s "$d" ECAP_AER+10.l=ffffffff 2>/dev/null || true
        setpci -s "$d" ECAP_AER+04.l=ffffffff 2>/dev/null || true
        setpci -s "$d" CAP_EXP+0a.w=000f:000f 2>/dev/null || true
    done
    echo "  POST $port: $(cat /sys/bus/pci/devices/$port/current_link_speed 2>/dev/null) x$(cat /sys/bus/pci/devices/$port/current_link_width 2>/dev/null)"
    echo "  POST $ep:   $(cat /sys/bus/pci/devices/$ep/current_link_speed 2>/dev/null) x$(cat /sys/bus/pci/devices/$ep/current_link_width 2>/dev/null)"
    lspci -vv -s "$port" 2>/dev/null | grep -E "LnkSta:|LnkCtl2:|CESta:|UESta:" | sed 's/^/    /'
}

{
    echo "=== tenstorrent-gen3-clamp started: $(date -Is) ==="
    clamp_pair "0000:82:00.0" "0000:83:00.0"
    clamp_pair "0000:40:03.1" "0000:42:00.0"
    echo "=== tenstorrent-gen3-clamp finished: $(date -Is) ==="
} >> "$LOG" 2>&1
exit 0
