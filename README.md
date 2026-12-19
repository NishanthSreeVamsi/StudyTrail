# StudyTrail

StudyTrail turns a textbook chapter into a revision session. Students can ask questions, practise with flashcards and quizzes, and follow page references back to the book. Teachers can use the same chapter to prepare a printable worksheet with a separate answer key.

**[Try StudyTrail](https://studytrail.streamlit.app/)** · Upload one chapter as a PDF (up to 40 pages and 30 MB). You don't need your own API key.

## A study session with StudyTrail

Imagine you've just read a science chapter on the water cycle. You remember the stages, but you're unsure how evaporation and transpiration differ. Upload the chapter, choose **Science**, and ask the **Tutor** in your own words.

> How does this chapter explain the difference between evaporation and transpiration? Show me where to look in the book, then give me five questions to check my understanding.

The Tutor can search the chapter, read relevant pages and create practice material. You can follow the steps it takes or go straight to a study tool.

| If you want to… | Open | What you can do |
| --- | --- | --- |
| Review before an exam | **Summary** | Choose quick revision, a detailed summary or exam preparation. |
| Remember key terms | **Flashcards** | Generate cards in English, Telugu or Hindi. |
| Find gaps in your understanding | **Quiz** | Answer multiple-choice questions, review explanations and retry. |
| Work through a problem | **Exercise solver** | Pick a detected exercise or select a page and edit the question before seeing the steps. |
| Study offline or prepare a handout | **Printable pack** | Combine the summary, cards and quiz you've generated. Print or save as PDF, with an optional answer key on a separate page. |

## How answers connect to the textbook

StudyTrail reads text directly from digital PDFs and uses optical character recognition (OCR) for scanned pages. It flags pages that may be hard to read so you know where to double-check the original.

Flashcards, quizzes and summaries use the chapter by default. Page references help you check the source. If you enable **Allow outside knowledge**, StudyTrail labels additional material. The exercise solver can also use outside knowledge to explain a solution.

AI can make mistakes, especially when reading scans or working through calculations. Check important answers against the textbook before using them in an exam or sharing a worksheet.

## Built with

[Streamlit](https://streamlit.io/) provides the interface. PyMuPDF and Tesseract extract chapter text, Google Gemini generates study material, and LangChain and LangGraph coordinate the Tutor's tools.
