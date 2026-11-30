import os
import random
from dotenv import load_dotenv

# Must load before Hugging Face imports so datasets cache stays on E: drive
load_dotenv(override=True)

import pandas as pd
from datasets import load_dataset

random.seed(42)

LABEL2ID = {"invoices": 0, "orders": 1, "contracts": 2}
OUTPUT_PATH = "data/train_dataset.csv"


def _extract_company_doc_text(row: dict) -> str:
    """Safely extract reading-order text from Company-document-dataset-v2 rows."""
    for key in ("file_content", "text", "ocr_text", "content"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) > 40:
            return val.strip()
    return ""


def stream_company_docs(subset: str, label_name: str, limit: int) -> list[dict]:
    """Stream English text rows from Company-document-dataset-v2 without decoding PDF binaries."""
    print(f"Streaming {limit} rows from Company-document-dataset-v2 ({subset})...")
    rows = []
    try:
        ds = load_dataset(
            "AyoubChLin/Company-document-dataset-v2",
            subset,
            split="train",
            streaming=True,
        )
        ds = ds.decode(False)  # Skip PDF binary decoding; read text columns only

        for item in ds:
            locale = str(item.get("locale", "en")).lower()
            if locale and not locale.startswith("en"):
                continue

            text = _extract_company_doc_text(item)
            if not text:
                continue

            rows.append(
                {
                    "text": text[:3500],
                    "label": LABEL2ID[label_name],
                    "category": label_name,
                    "source": f"hf_company_docs_{subset}",
                }
            )
            if len(rows) >= limit:
                break
    except Exception as exc:
        print(f"[WARN] Could not stream subset '{subset}': {exc}")
    print(f"  -> Collected {len(rows)} rows for {label_name} ({subset})")
    return rows


def stream_ledgar_contracts(limit: int) -> list[dict]:
    """Stream real SEC contract provisions from LexGLUE LEDGAR and group into contract docs."""
    print(f"Streaming {limit} contract docs from coastalcph/lex_glue (ledgar)...")
    headers = [
        "MASTER SERVICES AGREEMENT",
        "NON-DISCLOSURE AGREEMENT",
        "SOFTWARE LICENSE AGREEMENT",
        "COMMERCIAL LEASE AGREEMENT",
        "SUPPLY AND DISTRIBUTION CONTRACT",
        "CONSULTING SERVICES AGREEMENT",
        "EMPLOYMENT CONTRACT",
        "ANNUAL MAINTENANCE CONTRACT (AMC)",
    ]
    footers = [
        "IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.",
        "Governing Law: This Agreement shall be governed by and construed in accordance with applicable laws.",
        "Signed and delivered by Authorised Signatories of Party A and Party B.",
    ]
    rows = []
    try:
        ds = load_dataset("coastalcph/lex_glue", "ledgar", split="train", streaming=True)
        buffer = []
        for item in ds:
            clause = str(item.get("text", "")).strip()
            if len(clause) < 60:
                continue
            buffer.append(clause)
            if len(buffer) == 3:
                doc_text = (
                    f"{random.choice(headers)}\n"
                    f"Effective Date: {random.randint(1, 28):02d}/0{random.randint(1, 9)}/2026\n\n"
                    + "\n\n".join(buffer)
                    + f"\n\n{random.choice(footers)}"
                )
                rows.append(
                    {
                        "text": doc_text[:3500],
                        "label": LABEL2ID["contracts"],
                        "category": "contracts",
                        "source": "hf_lexglue_ledgar",
                    }
                )
                buffer = []
                if len(rows) >= limit:
                    break
    except Exception as exc:
        print(f"[WARN] Could not stream LexGLUE LEDGAR: {exc}")
    print(f"  -> Collected {len(rows)} rows for contracts (ledgar)")
    return rows


def add_ocr_noise(text: str) -> str:
    """Randomly inject CamScanner/OCR-style formatting artifacts."""
    if random.random() < 0.45:
        text = text.replace(": ", " : ").replace("₹", "Rs.")
    if random.random() < 0.35:
        text += "\nE & OE. Subject to local jurisdiction.\nScanned with CamScanner"
    return text


def generate_indian_domain_samples(per_class: int = 150) -> list[dict]:
    """Generate diverse Indian business docs + hard negatives with cross-class vocabulary."""
    cities = ["Pune", "Mumbai", "Nashik", "Bengaluru", "Hyderabad", "Chennai", "Gurugram", "Ahmedabad"]
    vendors = [
        "Neuroplus Pharma", "Apex Medicos & Surgicals", "Sahyadri Cloud Systems Pvt Ltd",
        "Deccan Logistics Solutions", "Kalyani Industrial Supplies", "Reliance Retail Mart",
        "Mahavitaran MSEDCL", "Bharat Diagnostics Centre", "TechNova India Pvt Ltd",
        "Shree Ganesh Hardware & Electricals", "Pinnacle Office Interiors", "Vanguard IT Services",
    ]
    buyers = [
        "Bhagawansingh Moriya", "Rohit Deshmukh", "FinCore Analytics Pvt Ltd",
        "Suyash Multispeciality Hospital", "Orion Manufacturing Ltd", "Zenith FinTech India",
        "Prakash Kulkarni", "Vertex Solutions Pune",
    ]
    items_pool = [
        ("3004", "DULAMAT-30 Tablets", 30, 152.81),
        ("3004", "ODIFLA D Capsules", 20, 215.34),
        ("8471", "Dell UltraSharp 27-inch Monitor", 5, 28500.00),
        ("9983", "AWS Cloud Support & Managed DevOps", 1, 85000.00),
        ("8504", "Online UPS 3KVA Battery Backup", 4, 18200.00),
        ("3004", "PARACIP 650 Strip", 15, 32.50),
        ("9983", "Annual ERP Maintenance & Support", 1, 120000.00),
        ("8471", "USB-C Enterprise Docking Station", 10, 6400.00),
    ]

    rows = []

    # 1. Indian Invoices / Bills of Supply / Cash Memos / Utility Bills (+ PO-ref hard negatives)
    for i in range(per_class):
        vendor = random.choice(vendors)
        buyer = random.choice(buyers)
        city = random.choice(cities)
        day, month = random.randint(1, 28), random.randint(1, 12)
        gstin = f"27{random.choice(['A','B','C','D'])}CHPD{random.randint(1000,9999)}C1ZX"
        chosen = random.sample(items_pool, k=random.randint(1, 3))
        subtotal = sum(qty * price for _, _, qty, price in chosen)
        gst = round(subtotal * 0.18, 2)
        net = round(subtotal + gst, 2)

        style = i % 4
        if style == 0:
            # Pharmacy / Retail Bill of Supply (matches CamScanner hospital/medical scans)
            lines = "\n".join(
                f"{idx+1} | {hsn} | {desc} | BATCH-{random.randint(100,999)} | 10/28 | {qty} | {price:.2f} | {qty*price:.2f}"
                for idx, (hsn, desc, qty, price) in enumerate(chosen)
            )
            text = (
                f"Bill Of Supply\n{vendor.upper()}\n{city}\nDate: {day:02d}/{month:02d}/2026\n"
                f"Memo No. CA/{random.randint(1000,9999)} | Patient/Customer: {buyer}\n"
                f"Sr | HSN Code | Description | Batch No. | Exp | Qty | M.R.P. | Amount\n{lines}\n"
                f"GSTIN: {gstin} State Code: 27\nGROSS: {subtotal:.2f}\nLESS: 0.00\nNET : {subtotal:.2f}"
            )
        elif style == 1:
            # Hard-negative Tax Invoice referencing a Purchase Order #
            po_ref = f"PO-2026-{random.randint(1000,9999)}"
            lines = "\n".join(
                f"- {desc} (HSN {hsn}) Qty: {qty} Rate: INR {price:.2f} Total: INR {qty*price:.2f}"
                for hsn, desc, qty, price in chosen
            )
            text = (
                f"TAX INVOICE\nSeller: {vendor}, {city}\nGSTIN: {gstin}\n"
                f"Invoice No: INV/26-27/{random.randint(100,9999)} | Invoice Date: {day:02d}-{month:02d}-2026\n"
                f"Reference Purchase Order No: {po_ref} | Billed To: {buyer}\n{lines}\n"
                f"Taxable Value: INR {subtotal:.2f} | CGST 9%: INR {gst/2:.2f} | SGST 9%: INR {gst/2:.2f}\n"
                f"Grand Total Payable: INR {net:.2f}\nDue Date: Net 30 Days via NEFT/UPI."
            )
        elif style == 2:
            # Cash Memo / Retail Receipt
            lines = "\n".join(f"{desc} x {qty} @ Rs.{price:.2f} = Rs.{qty*price:.2f}" for _, desc, qty, price in chosen)
            text = (
                f"CASH MEMO / RETAIL BILL\n{vendor} - {city} Branch\n"
                f"Receipt No: RCPT-{random.randint(10000,99999)} | Date: {day:02d}/{month:02d}/2026\n"
                f"Customer: {buyer}\n{lines}\nSubtotal: Rs.{subtotal:.2f}\n"
                f"Total Paid (UPI/Card): Rs.{subtotal:.2f}\nThank you for shopping with us."
            )
        else:
            # Utility / Telecom / Broadband Bill
            text = (
                f"MONTHLY UTILITY & SERVICE BILL\n{vendor} ({city} Circle)\n"
                f"Consumer / Account No: {random.randint(10000000,99999999)} | Bill No: BIL-{random.randint(1000,9999)}\n"
                f"Billing Period: 01/{month:02d}/2026 to 28/{month:02d}/2026 | Customer: {buyer}\n"
                f"Current Charges: Rs. {subtotal:.2f} | Taxes & Duties: Rs. {gst:.2f}\n"
                f"Total Amount Payable Before Due Date: Rs. {net:.2f}"
            )

        rows.append(
            {
                "text": add_ocr_noise(text),
                "label": LABEL2ID["invoices"],
                "category": "invoices",
                "source": "synthetic_indian_invoice",
            }
        )

    # 2. Indian Purchase Orders / Work Orders / Sales Orders (+ GST/Total hard negatives)
    for i in range(per_class):
        vendor = random.choice(vendors)
        buyer = random.choice(buyers)
        city = random.choice(cities)
        day, month = random.randint(1, 28), random.randint(1, 12)
        chosen = random.sample(items_pool, k=random.randint(1, 3))
        subtotal = sum(qty * price for _, _, qty, price in chosen)
        lines = "\n".join(
            f"{idx+1}. {desc} | HSN {hsn} | Ordered Qty: {qty} | Unit Rate: INR {price:.2f}"
            for idx, (hsn, desc, qty, price) in enumerate(chosen)
        )

        style = i % 3
        if style == 0:
            # Hard-negative PO containing GST, Grand Total, and "Send Invoice To" instructions
            text = (
                f"PURCHASE ORDER\nPO Number: PO/2026/{random.randint(1000,9999)}\n"
                f"Order Date: {day:02d}/{month:02d}/2026 | Expected Delivery Date: 28/{month:02d}/2026\n"
                f"Buyer: {buyer} | Supplier: {vendor}\n"
                f"Ship To: Warehouse {random.randint(1,6)}, Industrial Area, {city}\n"
                f"Items Requested:\n{lines}\n"
                f"Estimated Order Value (excl. GST): INR {subtotal:.2f}\n"
                f"Billing Instructions: Quote PO Number on delivery challan and submit tax invoice after delivery."
            )
        elif style == 1:
            text = (
                f"WORK ORDER & SERVICE REQUISITION\nWork Order ID: WO-{random.randint(10000,99999)}\n"
                f"Issued By: {buyer} | Assigned Vendor: {vendor}, {city}\n"
                f"Scope of Delivery:\n{lines}\n"
                f"Dispatch Mode: Express Logistics | Delivery Location: {city} Site Office\n"
                f"Please acknowledge receipt of this order and confirm dispatch schedule."
            )
        else:
            text = (
                f"SALES ORDER ACKNOWLEDGEMENT\nOrder Ref: SO-{random.randint(1000,9999)}\n"
                f"Date: {day:02d}-{month:02d}-2026 | Customer: {buyer} | Fulfilled By: {vendor}\n"
                f"Ordered Line Items:\n{lines}\n"
                f"Packaging & Dispatch Instructions: Deliver to {city} receiving dock.\n"
                f"Note: This is an order confirmation, not a payment demand."
            )

        rows.append(
            {
                "text": add_ocr_noise(text),
                "label": LABEL2ID["orders"],
                "category": "orders",
                "source": "synthetic_indian_order",
            }
        )

    # 3. Indian & Enterprise Contracts (+ hard negatives mentioning invoices/POs)
    for i in range(per_class):
        vendor = random.choice(vendors)
        buyer = random.choice(buyers)
        city = random.choice(cities)
        term = random.choice(["12 months", "24 months", "36 months", "3 years"])
        notice = random.choice(["30 days", "60 days", "90 days"])

        style = i % 3
        if style == 0:
            # Hard-negative MSA mentioning Purchase Orders and Monthly Invoices inside legal clauses
            text = (
                f"MASTER SERVICES AGREEMENT (MSA)\n"
                f"This Agreement is entered into on 01/0{random.randint(1,9)}/2026 between {buyer} ('Client') "
                f"and {vendor} ('Service Provider'), having its registered office in {city}.\n"
                f"1. Term & Termination: Valid for {term}. Either party may terminate with {notice} written notice.\n"
                f"2. Billing & Purchase Orders: Services requested via Purchase Orders shall be invoiced monthly "
                f"and settled within 30 days of invoice receipt.\n"
                f"3. Confidentiality & Indemnity: Both parties agree to strict non-disclosure and mutual indemnification.\n"
                f"4. Governing Law: Laws of India, subject to the exclusive jurisdiction of courts in {city}."
            )
        elif style == 1:
            text = (
                f"MUTUAL NON-DISCLOSURE AGREEMENT (NDA)\n"
                f"Effective Date: {random.randint(1,28):02d}/0{random.randint(1,9)}/2026\n"
                f"Parties: {buyer} and {vendor}.\n"
                f"Whereas the parties wish to evaluate a commercial partnership and exchange proprietary technical data, "
                f"both parties covenant not to disclose Confidential Information to any third party for {term}.\n"
                f"Arbitration shall be conducted under the Arbitration and Conciliation Act, 1996 at {city}."
            )
        else:
            text = (
                f"ANNUAL MAINTENANCE CONTRACT (AMC) & SLA\n"
                f"Executed between {buyer} ('Customer') and {vendor} ('Contractor') at {city}.\n"
                f"Contract Duration: {term} with automatic renewal unless cancelled with {notice} prior notice.\n"
                f"Service Level Commitment: 99.9% uptime guarantee, quarterly preventive maintenance, and 4-hour response SLA.\n"
                f"Limitation of Liability and Force Majeure clauses apply. Signed by Authorised Signatories."
            )

        rows.append(
            {
                "text": text,
                "label": LABEL2ID["contracts"],
                "category": "contracts",
                "source": "synthetic_indian_contract",
            }
        )

    return rows


def main():
    all_rows = []

    # Real open-source streamed samples (250 per class)
    all_rows.extend(stream_company_docs("invoice", "invoices", limit=150))
    all_rows.extend(stream_company_docs("receipt", "invoices", limit=100))
    all_rows.extend(stream_company_docs("purchase_order", "orders", limit=180))
    all_rows.extend(stream_company_docs("work_order", "orders", limit=70))
    all_rows.extend(stream_ledgar_contracts(limit=250))

    # Indian business formats + hard negatives + OCR noise (150 per class)
    all_rows.extend(generate_indian_domain_samples(per_class=150))

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["text"]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== Dataset Built Successfully ===")
    print(f"Saved to: {OUTPUT_PATH} ({len(df)} total rows)\n")
    print("Rows by category:")
    print(df["category"].value_counts().to_string())
    print("\nRows by source:")
    print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()