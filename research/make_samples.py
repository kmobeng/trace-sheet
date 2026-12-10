"""Generate the sample PDFs used by the research scripts.

Creates three A4 pages in data/samples/:
  text_heavy.pdf   many words, justified paragraphs (best case for matching)
  exam_page.pdf    exam-style page with numbered questions (the pilot use case)
  sparse_page.pdf  a short memo with few words (worst case)

Run from the repo root:
  python research/make_samples.py
"""

from pathlib import Path

import pymupdf

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"

# A4 in PDF points (1 pt = 1/72 inch). 595 x 842 pt = 210 x 297 mm.
A4 = pymupdf.paper_rect("a4")
MARGIN = 72  # 1 inch (25.4 mm)
BODY = pymupdf.Rect(MARGIN, MARGIN, A4.width - MARGIN, A4.height - MARGIN)

REGULAR = "tiro"  # Times-Roman, one of the 14 built-in PDF fonts
BOLD = "tibo"  # Times-Bold


def write_block(page, rect, text, size=11, font=REGULAR, align=pymupdf.TEXT_ALIGN_LEFT):
    """Write text into rect. Returns the y where the text ended.

    insert_textbox returns the unused height (negative if the text overflowed).
    """
    spare = page.insert_textbox(rect, text, fontname=font, fontsize=size, align=align)
    if spare < 0:
        raise ValueError(f"Text did not fit in {rect} (overflow {-spare:.1f} pt)")
    return rect.y1 - spare


def next_rect(y, gap=10):
    return pymupdf.Rect(BODY.x0, y + gap, BODY.x1, BODY.y1)


TEXT_HEAVY = [
    "Annual Report on Campus Water Supply",
    (
        "The university draws most of its water from the municipal supply, with two "
        "boreholes on the eastern side of the campus serving as a reserve during "
        "shortages. Over the past year, demand rose steadily as new hostels opened and "
        "laboratory use increased. Peak demand now occurs between six and nine in the "
        "morning, when students prepare for lectures, and again in the early evening. "
        "During these periods pressure in the upper floors of older buildings often "
        "falls below the level needed for showers and laboratory taps to work properly. "
        "The facilities office received more than three hundred complaints about low "
        "pressure, most of them from the two oldest residential halls."
    ),
    (
        "To understand the problem, the engineering team installed flow meters at the "
        "main inlet and at each large building. The data showed that roughly one fifth "
        "of the water entering the campus network is lost before it reaches any meter. "
        "Most of this loss comes from aging pipes laid more than forty years ago, "
        "together with a small number of illegal connections near the main gate. Leaks "
        "of this kind are difficult to find because the pipes run under roads and "
        "footpaths, and the soil absorbs the water before it reaches the surface. The "
        "team used acoustic listening equipment at night, when background noise is low, "
        "and located fourteen significant leaks in the first three months."
    ),
    (
        "Water quality was tested every week at twelve sampling points. All samples met "
        "national drinking water standards for bacteria, although chlorine levels at the "
        "far ends of the network were sometimes close to the lower limit. This happens "
        "when water stays in the pipes for a long time and the chlorine slowly breaks "
        "down. The report recommends flushing the dead ends of the network once a week "
        "and adding a small booster dosing point at the western storage tank. Borehole "
        "water was found to be harder than the municipal supply, which explains the "
        "scale deposits reported in kettles and water heaters in the eastern hostels."
    ),
    (
        "Several measures are proposed for the coming year. First, the oldest sections "
        "of pipe should be replaced in stages, beginning with the main line along the "
        "central road. Second, pressure reducing valves should be fitted where pressure "
        "is too high, since excess pressure increases leakage and wears out fittings. "
        "Third, a new elevated tank near the residential area would store water during "
        "the night and release it during the morning peak. Finally, the university "
        "should run a simple awareness campaign asking students and staff to report "
        "leaking taps and running toilets, which together waste a surprising amount of "
        "water across a campus of this size. With these steps, losses could fall by "
        "half within two years, and complaints about pressure should drop sharply."
    ),
    (
        "The cost of these works has been estimated by the estates department using "
        "prices from recent contracts. Pipe replacement is the largest item, followed by "
        "the elevated tank and its foundation. Valves, meters and the dosing point are "
        "relatively cheap, and could be installed within the current maintenance budget. "
        "Because the savings from reduced losses are paid back each month, the payback "
        "period for the whole programme is expected to be less than six years. The "
        "department also notes that several items could be combined with road repairs "
        "already planned for the next dry season, which would reduce excavation costs "
        "and limit disruption to traffic and pedestrians. A detailed schedule will be "
        "presented to the works committee at its next meeting for approval."
    ),
]


def make_text_heavy(path):
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    title, *paragraphs = TEXT_HEAVY
    y = write_block(page, pymupdf.Rect(BODY), title, size=14, font=BOLD)
    for para in paragraphs:
        y = write_block(page, next_rect(y, gap=8), para, size=11,
                        align=pymupdf.TEXT_ALIGN_JUSTIFY)
    doc.save(path)


EXAM_HEADER = [
    ("COLLEGE OF ENGINEERING", 13, BOLD),
    ("Department of Civil Engineering", 12, REGULAR),
    ("CE 251: Fluid Mechanics I    End of Semester Examination", 12, BOLD),
    ("Time allowed: 2 hours", 11, REGULAR),
]

EXAM_INSTRUCTIONS = (
    "Instructions: Answer ALL questions in Section A and any TWO questions in "
    "Section B. Write your index number on every answer booklet. Show all working "
    "clearly. Take the density of water as 1000 kg per cubic metre and g as 9.81 m/s2."
)

EXAM_QUESTIONS = [
    "SECTION A",
    (
        "1.  Define the following terms and give the SI unit of each: (a) dynamic "
        "viscosity, (b) kinematic viscosity, (c) surface tension.  [6 marks]"
    ),
    (
        "2.  State Pascal's law. Explain, with the help of a sketch, how a hydraulic "
        "press uses this law to lift a heavy load with a small applied force.  [6 marks]"
    ),
    (
        "3.  A rectangular gate 2 m wide and 3 m high is hinged at its top edge and "
        "holds back water whose surface is level with the hinge.\n"
        "     (a) Calculate the total hydrostatic force on the gate.  [4 marks]\n"
        "     (b) Find the depth of the centre of pressure below the hinge.  [4 marks]"
    ),
    "SECTION B",
    (
        "4.  Water flows through a horizontal pipe that narrows from 150 mm to 75 mm in "
        "diameter. The pressure in the wider section is 200 kPa and the flow rate is "
        "0.02 cubic metres per second. Neglecting losses, use the Bernoulli equation to "
        "find the pressure in the narrow section.  [10 marks]"
    ),
    (
        "5.  Explain the difference between laminar and turbulent flow. Describe how the "
        "Reynolds number is used to predict which type of flow will occur in a pipe, and "
        "state the typical critical values.  [10 marks]"
    ),
    (
        "6.  A venturi meter is used to measure flow in a water main. Describe its main "
        "parts and derive an expression for the discharge in terms of the pressure "
        "difference between the inlet and the throat.  [10 marks]"
    ),
]


def make_exam_page(path):
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    y = BODY.y0 - 4
    for text, size, font in EXAM_HEADER:
        y = write_block(page, next_rect(y, gap=4), text, size=size, font=font,
                        align=pymupdf.TEXT_ALIGN_CENTER)
    y = write_block(page, next_rect(y, gap=14), EXAM_INSTRUCTIONS, size=11)
    for item in EXAM_QUESTIONS:
        if item.startswith("SECTION"):
            y = write_block(page, next_rect(y, gap=16), item, size=12, font=BOLD)
        else:
            y = write_block(page, next_rect(y, gap=10), item, size=11)
    doc.save(path)


SPARSE = [
    ("MEMO", 14, BOLD),
    ("To: All heads of department", 11, REGULAR),
    ("From: Office of the Registrar", 11, REGULAR),
    (
        "Please submit final examination scripts to the Registry by Friday at noon. "
        "Late scripts cannot be processed before the board meeting. Thank you.",
        11,
        REGULAR,
    ),
]


def make_sparse_page(path):
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    y = BODY.y0 - 10
    for text, size, font in SPARSE:
        y = write_block(page, next_rect(y), text, size=size, font=font)
    doc.save(path)


def describe(path):
    """Print the page size in mm and the word count, as the Done-when check."""
    with pymupdf.open(path) as doc:
        page = doc[0]
        w_mm = page.rect.width / 72 * 25.4
        h_mm = page.rect.height / 72 * 25.4
        words = len(page.get_text("words"))
        print(f"{path.name:<16} pages={doc.page_count}  size={w_mm:.0f} x {h_mm:.0f} mm  "
              f"words={words}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    makers = {
        "text_heavy.pdf": make_text_heavy,
        "exam_page.pdf": make_exam_page,
        "sparse_page.pdf": make_sparse_page,
    }
    for name, make in makers.items():
        make(OUT_DIR / name)
    for name in makers:
        describe(OUT_DIR / name)


if __name__ == "__main__":
    main()
