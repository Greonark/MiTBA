from pathlib import Path

train = Path("src/train.py")
trainer = Path("src/utils/trainer.py")


def replace_once(path, old, new):
    text = path.read_text()

    n = text.count(old)

    if n != 1:
        raise RuntimeError(
            f"{path}: expected exactly 1 match, got {n}"
        )

    path.write_text(
        text.replace(old, new, 1)
    )


# ---------------------------------------------------------
# train.py:
# preserve legacy --missing_rate and add optional split args
# ---------------------------------------------------------

old = """        parser.add_argument('--missing_rate', type=float, default=0.7)
"""

new = """        parser.add_argument('--missing_rate', type=float, default=0.7)
        parser.add_argument(
            '--train_missing_rate',
            type=float,
            default=None,
            help='Optional train-only missing rate. Falls back to --missing_rate.'
        )
        parser.add_argument(
            '--val_missing_rate',
            type=float,
            default=None,
            help='Optional validation-only missing rate. Falls back to --missing_rate.'
        )
        parser.add_argument(
            '--test_missing_rate',
            type=float,
            default=None,
            help='Optional test-only missing rate. Falls back to --missing_rate.'
        )
"""

replace_once(train, old, new)


# ---------------------------------------------------------
# trainer.py:
# compute split rates with canonical-compatible fallback
# ---------------------------------------------------------

old = """        self.save_path = args.save_path
"""

new = """        self.save_path = args.save_path

        self.train_missing_rate = float(
            args.missing_rate
            if getattr(args, "train_missing_rate", None) is None
            else args.train_missing_rate
        )
        self.val_missing_rate = float(
            args.missing_rate
            if getattr(args, "val_missing_rate", None) is None
            else args.val_missing_rate
        )
        self.test_missing_rate = float(
            args.missing_rate
            if getattr(args, "test_missing_rate", None) is None
            else args.test_missing_rate
        )

        for _name, _value in (
            ("train", self.train_missing_rate),
            ("val", self.val_missing_rate),
            ("test", self.test_missing_rate),
        ):
            if not 0.0 <= _value <= 1.0:
                raise ValueError(
                    f"{_name}_missing_rate must be in [0,1], got {_value}"
                )

        print(
            "[ANGA_SPLIT_MISSING_RATE] "
            f"train={self.train_missing_rate:.4f} "
            f"val={self.val_missing_rate:.4f} "
            f"test={self.test_missing_rate:.4f}"
        )
"""

replace_once(trainer, old, new)


# Exactly three dataset-construction references exist:
# train / valid / test.
text = trainer.read_text()

needle = "missing_rate=args.missing_rate,"

if text.count(needle) != 3:
    raise RuntimeError(
        "trainer.py: expected exactly 3 missing_rate=args.missing_rate references"
    )

text = text.replace(
    needle,
    "missing_rate=self.train_missing_rate,",
    1,
)

text = text.replace(
    needle,
    "missing_rate=self.val_missing_rate,",
    1,
)

text = text.replace(
    needle,
    "missing_rate=self.test_missing_rate,",
    1,
)

trainer.write_text(text)

print("ANGA_SPLIT_RATE_PATCH=PASS")
