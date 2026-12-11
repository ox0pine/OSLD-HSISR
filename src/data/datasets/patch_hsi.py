from __future__ import annotations

from pathlib import Path

from src.data.datasets.base_hsi import BaseHSIDataset, SampleRecord


class PatchHSIDataset(BaseHSIDataset):
    def list_files(self, split: str) -> list[Path]:
        return sorted(self.get_split_dir(split).glob("*.mat"))

    def iter_split(self, split: str, limit: int | None = None) -> list[SampleRecord]:
        records: list[SampleRecord] = []
        max_records = None if limit is None else int(limit)
        for path in self.list_files(split):
            if max_records is not None and len(records) >= max_records:
                break
            payload = self.load_payload(path)
            if split == "test" and payload["hr"].ndim == 4:
                for index in range(int(payload["hr"].shape[0])):
                    if max_records is not None and len(records) >= max_records:
                        break
                    records.append(
                        self._make_record(
                            split=split,
                            sample_id=f"{path.stem}:{index}",
                            source_path=path,
                            hr=payload["hr"][index],
                            lrx4=payload["lrx4"][index],
                            lrx8=payload["lrx8"][index],
                        )
                    )
            else:
                records.append(
                    self._make_record(
                        split=split,
                        sample_id=path.stem,
                        source_path=path,
                        hr=payload["hr"],
                        lrx4=payload["lrx4"],
                        lrx8=payload["lrx8"],
                    )
                )
        return records
