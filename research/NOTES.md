# Research notes

## Task 1.10: Can I see it?

Question: at which shift sizes can people notice that words have been moved?

### Informal test (before the blind test)

- Date: 2026-12-15
- Sheet: exam page, marked at 0.2 mm (5 px at 600 dpi, about 0.21 mm), printed at ~97% (fit to page was on).
- Me (knew it was marked): word spacing looked uneven, but probably because I knew to look for it. Did not notice the left-margin wobble ("heavy load..." vs "surface is level..." lines start about 0.4 mm apart).
- 2 friends (not told anything): did not notice any difference until I pointed it out.
- First impression: 0.2 mm looks invisible to people who aren't looking for it.

### Blind test

Print `data/print/visibility_pack.pdf` at "Actual size" / 100%.
Do NOT open `data/print/visibility_key.txt` until the guesses below are written.

Printer used:
Date:

**Size check:** on an exam page sheet, the first line of the instructions ("Instructions: ... Write your") should measure 154.5 mm.
Measured: 150 mm (about 97%: printed without 'Actual size'). All 8 sheets shrank equally, so the comparison is still fair. Real shifts on paper: about 0.08, 0.21 and 0.29 mm.

#### My guesses

Exam page (sheets A-D). Which one is the original? A or C (very hard to tell)
Text-heavy page (sheets E-H). Which one is the original? F or H (oddness in the others not very noticeable). First written down as F or G; corrected to F or H after the key was opened.

| Sheet | Normal reading distance: anything odd? | Close up (word spacing, left margin): anything odd? | My guess (original / 0.1 / 0.2 / 0.3) |
|---|---|---|---|
| A | nothing clear | | original? |
| B | nothing reported | |  |
| C | nothing clear | | original? |
| D | clearly odd | |  |
| E | not very noticeable | |  |
| F | nothing clear | | original? |
| G | not very noticeable | |  |
| H | nothing clear | | original? |

#### Friends (not told what to look for)

Hand them the sheets for one page and ask: "Do any of these look different from the others?"

| Person | Page | Did they spot a difference? Which sheet? | Comments |
|---|---|---|---|
| | | | |
| | | | |

#### Answers (fill in after opening the key)

| Sheet | Actual | Did I guess right? |
|---|---|---|
| A | exam, original | Yes (one of two picks) |
| B | exam, 0.2 mm | Not picked as original, but nothing odd reported |
| C | exam, 0.1 mm | No: mistaken for the original |
| D | exam, 0.3 mm | Spotted as clearly odd |
| E | text-heavy, 0.3 mm | Not picked as original, but not very noticeable |
| F | text-heavy, 0.1 mm | No: mistaken for the original |
| G | text-heavy, 0.2 mm | Not picked as original, but not very noticeable |
| H | text-heavy, original | Yes (one of two picks) |

### Conclusion

Which shift sizes are noticeable? (to feed into task 2.10)

- 0.1 mm: not noticeable. Mistaken for the original on both pages.
- 0.2 mm: not clearly noticeable, but not mistaken for the original on either page. May be faintly visible to someone comparing sheets side by side.
- 0.3 mm: noticeable on the exam page (clearly odd), not very noticeable on the text-heavy page.
- Left margin wobble noticeable? Not mentioned in the blind test; not noticed at 0.2 mm in the informal test.
- Exam (left-aligned) vs text-heavy (justified): justified text hides shifts better, probably because its word spaces already vary.
- Limits: one blind tester, who knew the project. Friends only saw the 0.2 mm sheet in the informal test. Sheets printed at ~97%.
