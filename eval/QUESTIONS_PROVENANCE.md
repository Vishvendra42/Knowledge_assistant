# How eval/questions.jsonl was built

- 50 random chunks (seed 0) → `make questions` with `openai/gpt-oss-120b` (Groq) drafted question + exact evidence quote.
- 3 drafts auto-rejected (evidence not an exact 5–20 word quote) → 47 drafts.
- Review edits (by the AI coding assistant, not yet by the author):
  - #4 rewritten: 'What qualities are essential for relationships?' -> 'What qualities should healthy relationships between adolescents be built on?'
  - #7 rewritten: 'What happens to the levels of growth hormone and sex hormones in the blood?' -> 'What happens to the levels of growth hormone and sex hormones in the blood during puberty?'
  - #8 deleted: asks about 'the passage'; source is a learning-objectives list, not a fact  (was: What concern does the passage express about adolescent pregnancy?)
  - #14 deleted: too generic ('two types of reproduction'); answered in many chunks of several PDFs  (was: What are the two types of reproduction mentioned?)
  - #18 rewritten: 'What does sexual reproduction provide?' -> 'What does sexual reproduction provide great scope for?'
  - #25 deleted: asks about 'the passage'; learning-objectives list  (was: What does the passage ask to identify about human reproductive organs?)
  - #29 deleted: duplicate of #10 (where fertilisation occurs)  (was: Where does fertilisation take place?)
  - #30 deleted: source is an exercise prompt, not a fact  (was: What does the passage request regarding asexual and sexual modes of reproduction?)
  - #32 deleted: too generic; answered in several PDFs with different wording  (was: What two individuals are required for human reproduction?)- 21 unanswerable questions written on the same topic; each one's key terms were searched in the extracted text of all PDFs and candidates with hits (relaxin, hCG, Sertoli, prolactin, sperm survival) were dropped.
- Result: 62 questions (41 answerable, 21 unanswerable).
