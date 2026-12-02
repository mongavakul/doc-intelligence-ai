"""Generate synthetic sample documents (PDF, DOCX, TXT) for local demos."""

from pathlib import Path

import docx
import pymupdf


def create_samples(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic multi-page PDF
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        (
            "Northwind Cloud Services - Service Level Agreement (Synthetic Demo)\n\n"
            "1. Uptime Commitment: Northwind guarantees 99.95% monthly uptime for "
            "the Core Analytics Cluster.\n"
            "2. Support Response: Priority-1 production incidents receive an initial "
            "engineering response within 15 minutes, 24x7.\n"
            "3. Data Residency: All customer workloads remain pinned to the Zurich "
            "or Frankfurt EU regions."
        ),
        fontsize=11,
    )
    page2 = pdf.new_page()
    page2.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        (
            "Northwind Cloud Services - Pricing & Disaster Recovery (Page 2)\n\n"
            "4. Disaster Recovery: Recovery Point Objective (RPO) is 15 minutes and "
            "Recovery Time Objective (RTO) is 60 minutes.\n"
            "5. Subscription Fees: Enterprise tier is billed at $1,800/month with "
            "net-30 invoice payment terms.\n"
            "6. Termination: Either party may terminate with 60 days written notice."
        ),
        fontsize=11,
    )
    pdf.save(output_dir / "northwind_cloud_sla.pdf")
    pdf.close()

    # 2. Synthetic DOCX
    doc = docx.Document()
    doc.add_heading("Meridian Remote Work & Security Policy (Synthetic Demo)", level=1)
    doc.add_paragraph(
        "Employees may work remotely up to 4 days per week with manager approval. "
        "The annual home-office equipment stipend is $750 per employee."
    )
    doc.add_page_break()
    doc.add_heading("Device Security & Local AI Rules", level=2)
    doc.add_paragraph(
        "Confidential client contracts must only be analyzed on encrypted company "
        "laptops using approved local-first tools. Uploading sensitive documents "
        "to external public LLM APIs is strictly prohibited."
    )
    doc.save(output_dir / "meridian_security_policy.docx")

    # 3. Synthetic TXT
    txt_content = (
        "Horizon Vendor Comparison Notes (Synthetic Demo)\n"
        "================================================\n"
        "- Northwind Cloud Enterprise: $1,800/month, 99.95% uptime SLA, 15-min P1 response.\n"
        "- Alpine Compute Standard: $1,150/month, 99.5% uptime SLA, 4-hour P1 response.\n"
        "- Alpine Compute does not include automated cross-region failover (RPO 4 hours).\n"
        "- Recommendation: Select Northwind Cloud for mission-critical compliance workloads.\n"
    )
    (output_dir / "vendor_comparison_notes.txt").write_text(txt_content, encoding="utf-8")


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "samples"
    create_samples(target)
    print(f"Generated synthetic sample documents in {target}")
