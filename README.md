# StudyTrail

Upload one chapter PDF, pick a domain, and get flashcards, an MCQ quiz, summaries and a step-by-step
exercise solver. Answers are grounded in the PDF with page references; anything the model adds from
general knowledge is labelled as such.

Two ways to use it: the **Flashcards / Quiz / Summary / Exercise solver tabs** run a fixed pipeline (you pick
the output; one model call each), and the **Tutor (agent) tab** lets you ask in plain words ("make 8 flashcards
and a 5-question quiz", "what does the chapter say about acceleration?", "solve the first exercise") while an
agent chooses the tools and you watch each step.

## Deploy on Streamlit Community Cloud

Upload the extracted contents to GitHub with app.py, packages.txt and requirements.txt at the repository root. Include .streamlit/config.toml for the 30 MB upload limit. Select app.py in Community Cloud. In Advanced settings, add GOOGLE_API_KEY as a quoted string in Secrets. Use a dedicated deployment key. The default page limit is 40. Set MAX_PAGES as a quoted integer to override it.

## Try it

Upload a short science chapter, select Science and generate flashcards and a quiz. Open Printable pack to download the results. If no exercises are detected, select the page manually. All visitors share the configured Gemini quota.
