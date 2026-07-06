"""
生产客户数据批量导入脚本。
用法：python data/scripts/import_customers.py --file /path/to/customers.csv
      python data/scripts/import_customers.py --file /path/to/customers.json

CSV 列：name,phone,age,gender,allergy_history,budget_min,budget_max
JSON 格式：[{"name": "...", "phone": "...", ...}]
"""
import argparse
import asyncio
import json
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _load_file(file_path: str) -> list[dict]:
    p = Path(file_path)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    elif p.suffix == ".csv":
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader)
    else:
        raise ValueError(f"不支持的文件格式：{p.suffix}，请使用 .json 或 .csv")


async def import_customers(file_path: str):
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, Customer

    customers = _load_file(file_path)
    print(f"👥 待导入客户：{len(customers)} 条")

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        imported = 0
        for c in customers:
            try:
                customer = Customer(
                    name=c.get("name"),
                    phone=c.get("phone"),
                    age=int(c["age"]) if c.get("age") else None,
                    gender=c.get("gender"),
                    allergy_history=c.get("allergy_history") or None,
                    budget_min=float(c["budget_min"]) if c.get("budget_min") else None,
                    budget_max=float(c["budget_max"]) if c.get("budget_max") else None,
                )
                db.add(customer)
                imported += 1
            except Exception as e:
                print(f"  ⚠️  跳过一条记录：{e}")
        await db.commit()
    print(f"✅ 导入完成！{imported} 个客户已写入 MySQL。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量导入客户数据")
    parser.add_argument("--file", required=True, help="JSON 或 CSV 文件路径")
    args = parser.parse_args()
    asyncio.run(import_customers(args.file))
