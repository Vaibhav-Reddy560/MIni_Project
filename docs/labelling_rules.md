# How the real test mail was labelled

The real-mail test uses 148 of the student's mails. An AI assistant labelled them blind: for each
mail it saw only the date, sender, subject and PathOS's one-line summary. It never saw a draft
label, PathOS's answer or any model's answer. Two mails it couldn't decide were left out.

The four kinds are the ones `ontime label-mail` shows:

| Kind | Meaning |
|---|---|
| event | something at a set time you might attend: a class, talk, exam, meeting, fest |
| task | something you have to do or submit, usually by a date: an assignment, form, fee, registration |
| update | news that matters to you but asks nothing of you: results, a class moved, a notice, an order's or ride's status |
| ignore | promotions, newsletters, ads, social-media and app notifications |

The rules below were applied the same way to every mail:

| Mails like | Kind |
|---|---|
| A talk, lecture, workshop, conference, meeting or career fair from IEEE (section or society notices) or the college placement cell, on a set date | event |
| A hackathon held at a named place on set dates | event |
| A job or internship to apply for, or a competition to register or submit for, from the college placement cell | task |
| A Google Classroom post that asks you to do or submit something (assignment, lab program, meet your guide) | task |
| An online-course assignment that's due | task |
| A billing problem that needs paying | task |
| Bank debit alerts, ride receipts, security alerts, form receipts, failed build notices, account status | update |
| A Google Classroom post of notes or material with nothing asked; minutes of a meeting; a bank strike notice | update |
| Sales and offers, product launches, company newsletters and webinars, sponsored or magazine mail | ignore |
| LinkedIn invitations, acceptances and posts; follows and other social notifications | ignore |
| Opportunity platforms that are not the college's (internship and contest marketing) | ignore |

The assistant also helped write the synthetic mail generator. Its reading of these definitions may
therefore be closer to the training data than the student's would be, so the real-mail score may
be higher than it would be against the student's own labels. `ontime label-mail` lets the student
label mail themselves; once there are 30 of their own labels, every result switches to them.
