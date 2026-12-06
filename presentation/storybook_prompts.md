# Gemini Storybook prompts: the vSSM-Pager story

Names are Pakistani so they are easy to say: Rehan (the model), Sana (the camera/pager), Judge Manzoor (the McNemar test), Omar the fox (OPRM). The presentation uses the same names, plus Gul the Gatekeeper (the gate).

Gemini Storybook makes one illustrated book of about 10 pages from each prompt. The whole project won't fit in one book, so the story is split into **7 books** (Book 0 to Book 6) that you make one at a time. Each prompt stands on its own and stays under about 1,200 characters.

**How to use**
1. Open Gemini, choose **Storybook** (under Tools or Gems), and paste one prompt.
2. Paste the **style line** at the end of every prompt so all 7 books look alike.
3. If a page gets a number wrong, tell Gemini, e.g. "On page 6, the score is 0.68, not 0.86." Gemini sometimes changes numbers.
4. Read the books in order: 1 → 6. Book 0 is a one-book version for a quick overview.

**Characters (the same in every book)**
- **Rehan:** a small round robot who reads books one word at a time. He keeps only ONE page of notes, so he forgets old parts of long books. (Rehan = the AI model.)
- **Sana:** a little flying camera that takes photos of Rehan's notes page as he reads. (Sana = the pager; photos = saved memory snapshots, called anchors.)
- **Judge Manzoor:** a fair owl with glasses who counts how many answers got fixed and how many got broken. (The statistics test.)
- **Omar:** a clever rival fox who doesn't use a camera; he cuts the book into short pieces instead. (Omar = OPRM, the rival method.)

**Style line (add to the end of every prompt):**
> Style: warm, colourful children's picture book, soft watercolour, friendly round characters, simple words for ages 8–12, one short paragraph per page, show the numbers on signs or scoreboards.

---

## Book 0: The whole story in one book (quick overview)
> Write a 10-page children's story called "Rehan and the Camera". Rehan is a small robot who reads huge books one word at a time but keeps only one page of notes, so he forgets the beginning of very long books. His friend Sana, a flying camera, takes a photo of Rehan's notes every few pages. When someone asks a question at the end, Sana finds the best photo and lets Rehan peek at it, with no extra training needed. At first peeking too much made Rehan's writing messy, so they learned a rule: peek gently while reading, look properly when the question comes. In a 128,000-word book, Rehan went from 15 right answers out of 100 to about 70. But Omar the fox, who reads the book in short pieces, did even better, and on puzzles that need many facts together the camera didn't help at all. Judge the owl says: being honest about what works and what doesn't is what good scientists do. End with Rehan and Omar deciding to work together.

## Book 1: Why Rehan forgets (the problem and the idea)
> Write a 10-page children's story called "One Page of Notes". Rehan is a small robot who reads very long books one word at a time. He can only keep one page of notes, so to write new things he has to rub out old ones. In short books he remembers everything. In a book 128,000 words long, someone hides a secret number near the start, and when asked at the end, Rehan has forgotten it. Rehan feels sad. His friend Sana, a little flying camera, has an idea: "I'll take a photo of your notes page every few pages of the book. When a question comes, I'll find the photo that matches best and you can peek at it." Show Sana taking photos along a long road made of book pages. Show the question arriving, Sana shining a light on the right photo, and Rehan smiling as he remembers the secret number. End with: "But would it really work? They needed a fair judge."

## Book 2: The first test (the small model and the fair judge)
> Write a 10-page children's story called "The Fair Judge". Rehan the robot and Sana the camera test their idea on a smaller book of 16,000 words. Judge Manzoor, a wise owl with glasses, makes the rules fair: every test uses the same books, and he counts answers that got fixed and answers that got broken. He also brings a "fake photo" taken before the secret was written, to check the camera isn't just lucky. With real photos, Rehan answers right almost every time (from 23 out of 100 up to 100). The fake photo doesn't help, so the secret really comes from the photos. Then a problem: when Rehan peeks at photos all the time, his normal writing gets a little messy. They invent a "margin rule": only peek when an old photo matches better than what Rehan just read. Writing stays neat and answers stay right. Sana also learns that a simple timer (a photo every 2,000 words) beats fancy ideas. End with the judge stamping "PASSED".

## Book 3: Finding the right giant (the model search)
> Write a 10-page children's story called "The Search for the Right Giant". Rehan and Sana want to test their camera on a much bigger reader. They visit eight giant robot readers. Some giants are perfect and remember everything, so the camera has nothing to fix. Others get totally confused after a few thousand words and talk nonsense, and no photo can save them. Show the giants in a line, some sleeping, some confused, some proud. Finally they meet RWKV, a big, friendly 7-billion giant who stays calm and fluent even in a 128,000-word book but forgets the hidden secret number. When Sana gives him a perfect photo taken right after the secret, RWKV remembers it 75 times out of 100 instead of 20. Judge Manzoor nods: "This is the right giant: he forgets, but he can be helped." They also discover that the giant's middle floors don't need photos, only the bottom and top floors do. End with everyone ready for the big test.

## Book 4: The careful peek (the gate and the turn-aware rule)
> Write a 10-page children's story called "Peek Gently, Look Properly". Sana now takes photos for RWKV the giant, but the first try only works 35 times out of 100. Sana discovers why: the giant has many little heads, and only a few were allowed to peek. They let each head decide once, and the score jumps to 65–70. But now the giant peeks too much while reading normal pages, and his writing gets 7% worse. Then they try a very careful rule that peeks only after a strong match: the writing is fixed, but answers fall to 33. Show Sana and Rehan thinking hard at a big chalkboard. The winning idea: "Peek gently while reading the book, and look properly when the question comes." With this turn-aware rule, the giant's score goes from 17 to 77 out of 100, with 25 answers fixed and none broken, and his writing stays neat. Judge Manzoor says the chance this is luck is 6 in 100 million. End with a party.

## Book 5: The big checks (more prompts, fewer photos, faster camera)
> Write a 10-page children's story called "Checking Everything Twice". Judge Manzoor says: "A good scientist checks again on new books." Rehan, Sana and the giant read 120 brand-new 128,000-word books they had never seen. The camera still helps: 68 right out of 100 instead of 16, with 63 answers fixed and zero broken. Then Sana tries taking half as many photos, one every 4,000 words, which saves half the memory, and the score goes UP to 90 out of 100! Next, Sana notices she was stopping to wait after every page, which made reading twice as slow. She learns to keep moving, and now taking photos costs only 3 to 4 percent extra time. But peeking while reading still doubles the time, so that is the next thing to fix. Show a stopwatch, a smaller pile of photos, and a happy scoreboard. End with: "But a clever fox was waiting with a challenge."

## Book 6: The fox and the hard puzzle (honest limits)
> Write a 10-page children's story called "Omar's Challenge". Omar, a clever fox, says: "I don't need a camera. I cut the long book into short pieces, answer from each piece, and keep the answer I'm most sure about." On the secret-number test Omar gets 100 out of 100, better than the camera's 77. Then comes BABILong, a puzzle book where little story facts ("Mary went to the kitchen") are scattered through a giant book, and you must put them together. In very long books Rehan's giant gets only 4 out of 100, and the camera doesn't help at all, because it brings back only one memory and these puzzles need many facts. Omar gets 46. On a puzzle that needs three facts, Omar gets 32 and the camera only 10. Rehan feels sad, but Judge Manzoor says: "Finding out what doesn't work is still science. Write it down honestly." Sana has a new idea: "Omar, let's team up. You pick the right piece, and I help inside it." End with the fox, robot, camera and owl shaking hands, and a sign: "To be continued…"

---

## What each book teaches (for your own understanding)
| Book | Real research part | Key numbers |
|---|---|---|
| 0 | Whole project | 0.15 → 0.70 on passkey 128K; OPRM wins; BABILong neutral |
| 1 | Problem: fixed-size state forgets; idea: save state snapshots (anchors) and fuse one back in | 128K tokens |
| 2 | 1.3B Gated DeltaNet study: oracle, fake-photo control, margin gate, timer beats triggers | 0.23 → 1.00 at 16K; 1 anchor per 2K tokens |
| 3 | Model screen (8 models); RWKV-7 G1j 7.2B chosen; layer probe | oracle 0.20 → 0.75; layers 8–15 not needed |
| 4 | Gate journey: token-head 0.35, per-head 0.70, windowed 0.33, turn-aware 0.775 | +25/−0, p = 6×10⁻⁸ |
| 5 | Round 4: 120 fresh prompts, 4K spacing, sync-free speed fix | 0.68 vs 0.16 (+63/−0); 0.90 at 4K; anchors +3–4% time |
| 6 | Round 4: OPRM rival, BABILong | OPRM passkey 1.00; BABILong 128K base 0.04, pager 0.02, OPRM 0.46; three-fact (qa3) 32K base 0.06, pager 0.10, OPRM 0.32 |

If Gemini refuses or cuts a prompt for length, delete the last two sentences before the style line and try again.
