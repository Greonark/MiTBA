#!/usr/bin/env bash
set -euo pipefail

SRC="$HOME/MemPrompt_Clean/result"
DST="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Clean"

mkdir -p "$DST"

archive_ckpt () {
    TYPE="$1"
    SEED="$2"
    REL="$3"

    SRCFILE="$SRC/$REL"
    DESTDIR="$DST/$TYPE/seed$SEED"
    DESTFILE="$DESTDIR/best.ckpt"

    mkdir -p "$DESTDIR"

    if [ ! -f "$SRCFILE" ]; then
        echo "[ERROR] missing source:"
        echo "        $SRCFILE"
        exit 1
    fi

    if [ -e "$DESTFILE" ]; then
        echo "[SKIP] $TYPE seed$SEED already archived"
        return
    fi

    ln "$SRCFILE" "$DESTFILE"

    printf '%s\n' "$SRCFILE" > "$DESTDIR/source_path.txt"

    echo "[OK] $TYPE seed$SEED"
}

# ============================================================
# Text70
# ============================================================

archive_ckpt Text70 42 \
"HM_MemPrompt_Clean_Text70_Correct_LR1e3_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=18-step=646.ckpt"

archive_ckpt Text70 20 \
"HM_MemPrompt_Clean_Text70_Correct_LR1e3_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=0-step=34.ckpt"

archive_ckpt Text70 1 \
"HM_MemPrompt_Clean_Text70_Correct_LR1e3_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=16-step=578.ckpt"

archive_ckpt Text70 8 \
"HM_MemPrompt_Clean_Text70_Correct_LR1e3_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=19-step=680.ckpt"

archive_ckpt Text70 26 \
"HM_MemPrompt_Clean_Text70_Correct_LR1e3_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=19-step=680.ckpt"


# ============================================================
# Image70
# ============================================================

archive_ckpt Image70 42 \
"HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"

archive_ckpt Image70 20 \
"HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=8-step=306.ckpt"

archive_ckpt Image70 1 \
"HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"

archive_ckpt Image70 8 \
"HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"

archive_ckpt Image70 26 \
"HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=11-step=408.ckpt"


# ============================================================
# Both70
# ============================================================

archive_ckpt Both70 42 \
"HM_MemPrompt_Clean_Both70_Correct_LR1e3_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"

archive_ckpt Both70 20 \
"HM_MemPrompt_Clean_Both70_Correct_LR1e3_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=14-step=510.ckpt"

archive_ckpt Both70 1 \
"HM_MemPrompt_Clean_Both70_Correct_LR1e3_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"

archive_ckpt Both70 8 \
"HM_MemPrompt_Clean_Both70_Correct_LR1e3_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"

archive_ckpt Both70 26 \
"HM_MemPrompt_Clean_Both70_Correct_LR1e3_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"


echo
echo "============================================================"
echo "Canonical Hateful Memes Clean archive completed"
echo "============================================================"

find "$DST" -type f -o -type l | sort
