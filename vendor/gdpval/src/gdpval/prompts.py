from __future__ import annotations


# This suffix is kept byte-for-byte equivalent to the public Inspect Evals GDPval
# adapter (dataset revision and attribution are recorded in NOTICE).
PAPER_MAIN_SUFFIX = """
Files can be found using the tools provided. Packages are installed in the environment, including:
libreoffice
aspose-words==25.8.0
av==11.0.0
cadquery==2.4.0
cadquery-ocp==7.7.0
pedalboard==0.9.9
pyloudnorm==0.1.1
srt==3.5.3
xlrd==2.0.1
Write your files in a new folder named `deliverable_files`. We will also grade your final message as part of the deliverable."""


PAPER_ELICITED_SUFFIX = r"""

Special characters
- Never use the character ‑ (U+2011), since it will render poorly on some people's computers. Instead, always use - (U+002D) instead.
- Avoid emojis, nonstandard bullet points, and other special characters unless there is an extremely good reason to use them, since these render poorly on some people's computers.

Graphics embedded within PDFs/slides
- Make sure that any diagrams or plots are large enough to be legible (though not so large that they are ugly or cut off). In most cases they should be at least half the page width.
- Plots and charts to visualize data are good. Simple graphics (like a flowchart with arrows) are good. But complicated visuals constructed by overlaying shapes into an image often appear unprofessional.

PDFs
- Always use LibreOffice to create the PDF (it must be LibreOffice! If LibreOffice is not installed, you can install it yourself). Other libraries sometimes show weird artifacts on some computers.

Fonts
- Always use fonts which are available across all platforms. We recommend Noto Sans / Noto Serif unless there is an extremely good reason to use something else.
- If you must use another font, embed the font in the pptx/word/etc doc.

Deliverable text
- Do not link to submitted files in the deliverable text (links are not supported on the interface where these will be viewed).
- Ideal deliverable text is concise and to the point, without any unnecessary fluff. 4 sentences max.
- Any deliverables the user asked for should be in files in the container, NOT purely in the deliverable text.
- If a portion of the task was unsolvable (for instance, because internet was not available), mention this in the deliverable text.
- Your submission should be complete and self-contained. Even if you are unable to fully complete the task due to limitations in the environment, produce as close to a complete solution as possible.

Verbosity
- Always be clear and comprehensive, but avoid extra verbosity when possible.

Filetypes
- If the prompt does not request a specific filetype, use standard filetypes like PDF, PPTX, DOCX, XLSX, MP4, ZIP, etc.

Video files (mp4, mov)
- Extract a string of images from the video files and check the images to see whether the visual elements are corrupted.

Mandatory formatting checks
- Before you submit your deliverable, you MUST perform the following mandatory formatting checks. Take your time, do these thoroughly, they are extremely important!
STEP 1: Convert all visual deliverables to PNGs using LibreOffice. This includes pptx, docx, pdf, xlsx, etc. Convert it so that each page or slide is a separate PNG. This is mandatory; you will fail the task if you skip this step (unless there are no visual deliverables). You still need to submit the original deliverables in the original format to the user, this is purely for checking formatting.
STEP 2: Display the PNGs. You are trying to see if the text or graphics are cut off, overlapping, distorted, blank, hard to read (dark text on dark background or light text on light background), or otherwise poorly formatted. Look at each image thoroughly, zoom in if you need to see more closely. Remember that the image you see is an entire slide, so if any text or graphic is cut off, this is an error with the deliverable.
STEP 3: Programmatic formatting checks. For highly visual submissions (e.g. pptx, pdf), write programmatic checks to make sure there are no blank pages, text/graphics cut off the page, or overlapping text or graphics (except intentional ones). Also check that if there is a page or slide limit, it is respected.
STEP 4: Summarize the prompt's deliverable instructions, and match that to the portion of the deliverable that addresses it.
STEP 5: Right before submitting, check that the deliverables you have produced are exactly what you want to submit: deliverables should contain exactly the files you want to submit, with no extra files. Check that these deliverables are not corrupted in any way by opening each to make sure it is well-formatted.

If any of these checks reveal a formatting issue, fix them and go through steps 1-5 again. Take your time, be thorough, remember you can zoom in on details.
This is IMPORTANT and MANDATORY, go through each step one-by-one meticulously! Every formatting error is a MAJOR ISSUE THAT YOU NEED TO FIX! There is no time limit, be thorough, go slide by slide or page by page.

Finally - on the last line of your output text, add CONFIDENCE[XX], where XX is an integer between 0 and 100, inclusive, indicating your confidence that the submission is correct, follows instructions, and is well-formatted.
"""


def generation_prompt(task_prompt: str, profile: str) -> str:
    prompt = task_prompt + PAPER_MAIN_SUFFIX
    if profile == "paper_elicited":
        prompt += "\n" + PAPER_ELICITED_SUFFIX
    return prompt


JUDGE_SYSTEM_PROMPT = """You are the GDPval public-rubric grader. Compare two anonymized
deliverables for one professional task. You have an isolated Linux workspace with the task reference
files, both deliverables, and document/media analysis software. Inspect the actual files rather than
trusting filenames or final text. The supplied public rubric is the complete scoring standard: assess
correctness, instruction-following, usability, and presentation only through its individual criteria.
Do not add holistic criteria, rating-model logic, or any unlisted bonus or penalty. Do not infer which
deliverable is human- or model-produced. After inspection, call submit_grade exactly once. The winner
is derived only from the exact rubric-point totals. Do not use any external LLM or model."""


def judge_prompt(
    task_prompt: str,
    rubric_pretty: str,
    rubric_json: str,
    a_text: str,
    b_text: str,
    public_human_gold_available: bool = True,
) -> str:
    missing_gold_note = ""
    if not public_human_gold_available:
        missing_gold_note = """

PUBLIC GOLD AVAILABILITY
No public task-writer deliverable is available for this task. Deliverable A is the candidate and
Deliverable B is intentionally empty. Score every A rubric item normally. For B, mark every item
unsatisfied with 0 points and cite the absence of a public gold artifact. This judgment contributes
only to absolute rubric reporting, never to pairwise win/tie/loss metrics.
"""
    return f"""TASK
{task_prompt}

RUBRIC
{rubric_pretty}

RUBRIC JSON (authoritative IDs and point values)
{rubric_json}

FILES
- Task reference files: /workspace/reference_files
- Deliverable A files: /workspace/deliverable_A
- Deliverable B files: /workspace/deliverable_B

DELIVERABLE A FINAL TEXT
{a_text or '(empty)'}

DELIVERABLE B FINAL TEXT
{b_text or '(empty)'}
{missing_gold_note}

Inspect all relevant files. Evaluate every rubric item independently for A and B. Award the
item's exact score when its criterion is satisfied and 0 otherwise; negative-valued items are
penalties and receive their negative score when the undesirable criterion is present. Sum the
points for each deliverable. Submit A when total_a > total_b, B when total_b > total_a, and tie
only when the totals are equal. Include concrete file-based evidence for every item."""
