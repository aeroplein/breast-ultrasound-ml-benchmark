from csv import DictReader
from io import TextIOWrapper


def read_csv_rows(zip_archive, csv_path):
    with zip_archive.open(csv_path) as csv_bytes:
        with TextIOWrapper(csv_bytes, encoding="utf-8-sig", newline="") as csv_text:
            csv_reader = DictReader(csv_text)
            return csv_reader.fieldnames or [], list(csv_reader)