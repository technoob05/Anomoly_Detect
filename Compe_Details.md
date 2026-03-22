NTIRE Workshop & Challenges @ CVPR 2026 —— Anomaly Detection of Face Enhancement for UGC Images
1. Backgroud
In an era of highly developed short-video and social media platforms, image enhancement and restoration technologies have been deeply integrated into various User-Generated Content (UGC) creation workflows. Whether it is one-click facial beautification, portrait retouching in photo applications, or the rapidly advancing Text-to-Image/Image-to-Image generative enhancement in recent years, these technologies have achieved remarkable improvements in image quality and visual appeal in real-world scenarios.

However, alongside the leaps in generative model capabilities, new problems are emerging at an accelerated pace:

Structural and semantic distortions: e.g., misaligned facial structures, missing or deformed facial organs, and abnormal proportions between faces and bodies;
Detail and texture anomalies: e.g., "over-smoothing" of skin textures, fabricated high-frequency details, and local blocky artifacts;
Issues in semantically sensitive regions: e.g., tampered facial identity features, erroneously generated expressions, and unrealistic facial lighting and shading;
Content compliance and trust crises: facial inaccuracies, text errors, trademark tampering, etc., which not only degrade visual quality but also trigger risks related to copyright, privacy, and content credibility.
In short-video and social media contexts, the human face is the most focused and sensitive area for users: it directly affects the aesthetic quality of works, the accuracy of creators’ expressions, and the trust of audiences. Once anomalies occur in facial enhancement, they will not only ruin the visual experience but also potentially contradict the original intentions of creators, and even lead to user complaints and platform risks.

Against this backdrop, the "Anomaly Detection of Face Enhancement for UGC Images" competition focuses on "anomaly detection in facial enhancement for real-world UGC scenarios", driving joint exploration by academia and industry into this critical yet under-researched problem.

The top ranked participants will be awarded and invited to describe their solution to the associated NTIRE at CVPR 2026. The results of the challenge will be published at NTIRE 2026 workshop (CVPR Proceedings).

2. Task Definition
Participants are required to complete the following tasks using the provided paired image data, with a focus on accurately identifying and evaluating facial anomalies induced by enhancement processes.

Input
I
orig
I 
orig
​
 : Raw UGC image (the unenhanced/unrestored version);
I
enh
I 
enh
​
 : Image processed by enhancement, restoration, or generative techniques (the face-enhanced version).
Output
To ensure a fair and automated evaluation, participants must provide the following four components.The final submission must be a JSON file containing the fields: object_id, anomaly_status, bboxes, category_ids, scores, and severities. For samples judged to have no abnormalities, the fields bboxes, category_ids, scores, and severities should be empty lists.

(1) Anomaly Status (Judgement)
Definition: For each sample, a preliminary check is performed to determine whether any facial abnormality is present. If a facial anomaly is detected, the value of the anomaly_status field is set to 1 (Yes); otherwise, it is set to 0 (No).
Role: Serves as a binary indicator to flag the presence or absence of facial anomalies in each sample for subsequent analysis or filtering.
(2) Anomaly Localization (Bounding Boxes)
For each detected anomaly, provide the pr`ecise location using a bounding box.

Format: [x_min, y_min, width, height] in absolute pixel coordinates.

Requirement: The box should tightly encompass the region affected by the anomaly (e.g., the specific area of structural distortion or texture abnormality).

(3) Anomaly Classification (Categorization)
Identify the specific type of anomaly from the following five predefined categories. Each bounding box must be assigned a Category ID:

ID 0 (Erroneous Generation of Blurred Portraits): The model incorrectly generates facial structures or features that severely mismatch the original person's identity when enhancing blurred or low-quality inputs;
ID 1 (Structural Distortion): Enhanced facial features or proportions deviate from natural anatomical characteristics, resulting in distorted shapes or misaligned connections between the face and neck;
ID 2 (Facial Artifacts): Artificial traces such as ghosting, trailing, or color patches appear on the face, degrading visual quality and creating a "dirty" or unnatural appearance;
ID 3 (Facial Texture Abnormalities): The enhanced skin texture is inconsistent with the original, characterized by an over-smoothed "plastic" look or the erroneous enhancement of noise into fake details like stubble;
ID 4 (Facial Color Difference): There is a significant discrepancy in skin tone or color balance between the enhanced face and the original image or adjacent body parts like the neck.
(4) Detection Confidence Score (
S
c
o
n
f
S 
conf
​
 )
Definition: A continuous value in the range [0, 1] representing the probability that the detected region contains a genuine anomaly.
Role: This score is used to rank detections for the Precision-Recall curve calculation. Higher scores indicate the model is "certain" that this is a failure case.
(5) Anomaly Severity Score (
S
s
e
v
S 
sev
​
 )
Definition: A continuous value in the range [-5,0] quantifying the degree of perceptual damage. -5 represents the highest severity, and 0 represents no abnormality.;
Role: To reflect the degree of damage to user perception and content expression.
3. Important Dates
18.02.2026 Development phase starts
21.02.2026 Training data and development inputs are shared with the participants
18.03.2026 Development phase ends
19.03.2026 Testing phase starts
25.03.2026 Testing phase ends
28.03.2026 Preliminary test results release to the participants
10.04.2026 Paper submission deadline for entries from the challenge
Organizers
Yan Zhong (Peking University & Bytedance) zhongyan946@gmail.com

Qiufang Ma (Bytedance) maqiufang.cv@bytedance.com

Zhen Wang (Bytedance) wangzhen3560@bytedance.com

Radu Timofte (University of Würzburg) radu.timofte@uni-wuerzburg.de

WeChat Group
Join our WeChat group for Q&A. You can also contact us directly via email.

WeChat group QR code
Evaluation:
During the evaluation process, we consider the most fair and discriminative ranking scheme to be the use of Severity-Weighted Mean Average Precision (Severity-Weighted mAP).

The following are the detailed ranking logic and calculation steps:

🏆 Comprehensive Ranking Calculation Scheme
The Final Score is computed as a weighted combination of three core dimensions:

Anomaly Judgement Accuracy (
S
j
u
g
S 
jug
​
 ) ：Evaluates the model’s accuracy in identifying samples with anomalies.
Detection & Classification Score (
S
d
e
t
S 
det
​
 ) ：Assesses whether the model can precisely locate anomalies and correctly classify their types.
Severity Estimation Accuracy (
S
r
e
g
S 
reg
​
 ) ：Examines whether the model’s assessment of anomaly severity is consistent with that of human experts.
F
i
n
a
l
S
c
o
r
e
=
S
j
u
g
∗
(
w
1
∗
S
d
e
t
+
w
2
∗
S
r
e
g
)
Final 
S
​
 core=S 
jug
​
 ∗(w 
1
​
 ∗S 
det
​
 +w 
2
​
 ∗S 
reg
​
 )

(
w
1
=
0.7
,
w
2
=
0.3
)
(w 
1
​
 =0.7,w 
2
​
 =0.3)

Phase 1: Calculate 
S
j
u
g
S 
jug
​
  (based on F1 Score)
The F1 Score is the harmonic mean of Precision and Recall.

Its core idea is to strike a balance between Precision and Recall. A high F1 Score indicates that the model performs well in both Precision and Recall.

Calculation steps:
Precision ：Of all the samples predicted as positive by the model, how many are actually positive?
Precision
=
TP
TP
+
FP
Precision= 
TP+FP
TP
​
 

Recall ：Of all the samples that are actually positive, how many were successfully predicted by the model?
Recall
=
TP
TP
+
FN
Recall= 
TP+FN
TP
​
 

Formula for F1 Score ： The harmonic mean of Precision and Recall.
F
1
=
2
×
Precision
×
Recall
Precision
+
Recall
F 
1
​
 =2× 
Precision+Recall
Precision×Recall
​
 

Phase 2: Calculate 
S
d
e
t
S 
det
​
  (based on Improved mAP)
This is the cornerstone of the ranking. Instead of using a single IoU threshold, we use the COCO-style mAP@[.5:.95].

Calculation steps:
Extract the Prediction Results : Select from the samples that the model predicted as having facial abnormalities only those samples that actually contain facial abnormalities, for subsequent evaluation.

Confidence Ranking : All predicted bounding boxes submitted by participants are ranked in descending order based on 
S
c
o
n
f
S 
conf
​
 .

Matching and De-duplication ：

Under a specified IoU threshold (e.g., 0.5), compute the overlap between predicted bounding boxes and Ground Truth (GT).
TP (True Positive) ： IoU > threshold and the category (ID 0–4) matches exactly.
FP (False Positive) ： IoU is too low, incorrect category, or duplicate detections of the same GT (for the same GT, only the highest-scoring prediction is counted as TP).
Calculating AP (Average Precision) ：
For the 5 anomaly classes, draw the Precision-Recall curve for each class separately.
Compute the area under the curve (AUC) to obtain the 
A
P
c
AP 
c
​
  for each class.
Calculating mAP ： The mAP (
S
d
e
t
S 
det
​
 ) is the average of the AP scores for each category.
Phase 3： Calculate 
S
r
e
g
S 
reg
​
  (Severity Fit Degree)
Evaluate whether the model can distinguish between “fatal anomalies” and “minor defects”.

Calculation steps:
Sample Filtering ：Only score the predicted bounding boxes that are classified as TP (True Positive) in the 
S
d
e
t
S 
det
​
  stage (i.e., correctly detected).

Error Calculation ：Use MAE (Mean Absolute Error) to calculate the difference between the predicted 
S
s
e
v
S 
sev
​
  and the expert-annotated 
S
g
t
S 
gt
​
 .

M
A
E
=
1
N
T
P
∑
i
=
1
N
T
P
∣
S
s
e
v
(
i
)
−
S
g
t
(
i
)
∣
MAE= 
N 
TP
​
 
1
​
  
i=1
∑
N 
TP
​
 
​
 ∣S 
sev
(i)
​
 −S 
gt
(i)
​
 ∣

Score Transformation ：To ensure higher scores are better (normalized to 0-1), perform the following transformation:
S
r
e
g
=
max
⁡
(
0
,
1
−
M
A
E
/
5
)
S 
reg
​
 =max(0,1−MAE/5)

If the average error of model prediction exceeds 5.0 (although impossible within the 0-1 range), the score for this item will be 0.

Notes
Data Format Standardization : Participants are required to submit a JSON file containing the fields: object_id, anomaly_status, bboxes, category_ids, scores, and severities.

Penalty Mechanism : To prevent participants from maliciously submitting thousands of bounding boxes with extremely low confidence scores (spray-and-pray strategy) to artificially boost 
S
d
e
t
S 
det
​
 , a limit of maximum 10 bounding boxes per sample is imposed before 
S
d
e
t
S 
det
​
  calculation.


Anomaly Detection of Face Enhancement for UGC Images Challenge
Organizers
The NTIRE2026 Ambient Lighting Normalization Challenge is organized jointly with the NTIRE 2026 workshop. The results of the challenge will be published at NTIRE 2026 workshop and in the CVPR 2026 Workshops proceedings.

Yan Zhong (zhongyan946@gmail.com), Qiufang Ma (maqiufang.cv@bytedance.com), Zhen Wang (wangzhen3560@bytedance.com), and Radu Timofte (Radu.Timofte@uni-wuerzburg.de) are the contact persons and direct managers of the NTIRE2026 Ambient Lighting Normalization Challenge.

More information about NTIRE workshop and challenge organizers is available here: https://cvlai.net/ntire/2026/Anomaly Detection of Face Enhancement for UGC Images Challenge Rules @ NTIRE2026 @ CVPR2026
These are the official rules (terms and conditions) that govern how the NTIRE2026 Challenge on Anomaly Detection of Face Enhancement for UGC Images will operate. This challenge will be simply referred to as the "challenge" or the "contest" throughout the remaining part of these rules and may be named as "NTIRE" or "Anomaly Detection of Face Enhancement" benchmark, challenge, or contest, elsewhere (our webpage, our documentation, other publications).

In these rules, "we", "our", and "us" refer to the organizers (contact emails of the organizing team will be provided on the official webpage) of the NTIRE challenge and "you" and "yourself" refer to an eligible contest participant.

Note that these official rules can change during the contest until the start of the final phase. If at any point during the contest the registered participant considers that they can no longer meet the eligibility criteria or does not agree with the changes in the official terms and conditions, then it is the responsibility of the participant to send an email to the organizers to be removed from all the records. Once the contest is over, no change is possible in the status of the registered participants and their entries.

1. Contest Description
This is a skill-based contest and chance plays no part in the determination of the winner(s).

The goal of the contest is to detect anomalies induced by face enhancement processes in User-Generated Content (UGC) images and assess the severity of such anomalies, which is called Anomaly Detection of Face Enhancement for UGC Images. This contest focuses on addressing the gap between "visually appealing" and "semantically reliable" face enhancement in real-world UGC scenarios.

Focus of the contest: A dedicated dataset adapted for the specific needs of the challenge will be made available. The dataset consists of paired UGC images (raw images and their enhanced versions) with diverse real-world scenarios and enhancement-induced face anomalies. We will refer to this dataset, its partitions, and related materials as the NTIRE2026 Anomaly Detection of Face Enhancement Benchmark. The dataset is divided into training, validation, and testing data. We focus on the accuracy of anomaly detection, the correctness of anomaly type classification, the rationality of severity assessment, and the robustness of models across different enhancement methods and UGC types.

The participants will not have access to the ground truth annotations (anomaly type, severity, and face region) from the test data. The ranking of the participants is based on the performance of their methods on the test data. The participants will provide descriptions of their methods, details on (run)time complexity, platform, and (extra) data used for modeling. The winners will be determined according to their entries, the reproducibility of the results and uploaded codes or executables, and the above-mentioned criteria as judged by the organizers.

2. Tentative Contest Schedule
The registered participants will be notified by email if any changes are made to the schedule. The schedule is available on the NTIRE workshop webpage and on the Overview of the CodaBench competition. Key milestones (tentative) include dataset release, validation phase opening, final test phase opening, submission deadline, result announcement, and workshop presentation.

3. Eligibility
You are eligible to register and compete in this contest only if you meet all the following requirements:

You are an individual or a team of people willing to contribute to the open tasks, who accepts to follow the rules of this contest;

You are not an NTIRE challenge organizer or an employee of NTIRE challenge organizers;

You are not involved in any part of the administration and execution of this contest;

You are not a first-degree relative, partner, or household member of an employee or an organizer of the NTIRE challenge or of a person involved in any part of the administration and execution of this contest.

This contest is void wherever it is prohibited by law.

Entries submitted but not qualified to enter the contest are considered voluntary. For any entry you submit, NTIRE reserves the right to evaluate it for scientific purposes; however, under no circumstances will such entries qualify for sponsored prizes. If you are an employee, affiliated with, or representative of any of the NTIRE challenge sponsors, you are allowed to enter the contest and get ranked. However, if you rank among the winners with eligible entries, you will receive a diploma award.

NOTE: Industry and research labs are allowed to submit entries and compete in both the validation phase and final test phase. However, to get officially ranked on the final test leaderboard and be eligible for awards, the reproducibility of the results is mandatory. Therefore, participants need to make available and submit their codes or executables. All top entries will be checked for reproducibility and marked accordingly.

We will have 3 categories of entries in the final test ranking:

Checked with publicly released codes;

Checked with publicly released executables;

Unchecked (with or without released codes or executables).

4.Entry
In order to be eligible for judging, an entry must meet all the following requirements:

Entry contents: The participants are required to submit prediction results (anomaly detection labels, severity scores, and optional face region annotations) and code or executables. To be eligible for prizes, the top-ranking participants should publicly release their code or executables under a license of their choice, selected from popular OSI-approved licenses (http://opensource.org/licenses), and make their code or executables online accessible for a period of not less than one year following the end of the challenge (applies only to the top three ranked participants of the competition). To enter the final ranking, participants will need to fill out a survey (fact sheet) briefly describing their method. All participants are also invited (not mandatory) to submit a paper for peer-reviewing and publication at the NTIRE Workshop and Challenges (to be held in June 2026). To be eligible for prizes, the participant’s score must improve the baseline performance provided by the challenge organizers.

Use of data provided: All data provided by NTIRE are freely available to the participants from the challenge’s website under the license terms provided with the data. The data are available only for open research and educational purposes, within the scope of the challenge. NTIRE and the organizers make no warranties regarding the database, including but not limited to warranties of non-infringement or fitness for a particular purpose. The copyright of the images remains the property of their respective owners. By downloading and using the data, you accept full responsibility for using the data. You shall defend and indemnify NTIRE and the organizers, including their employees, Trustees, officers, and agents, against any and all claims arising from your use of the data. You agree not to redistribute the data without this notice.

Data details:

Test data: The organizers will use the test data for the final evaluation and ranking of the entries. The ground truth test data will not be made available to the participants during the contest.

Training and validation data: The organizers will make available to the participants a training dataset with complete ground truth annotations (face regions, anomaly types, severity levels) and a validation dataset with partial annotations for method tuning and model selection. At the start of the final phase, the test data (paired UGC images without annotations) will be made available to registered participants.

Post-challenge analyses: The organizers may also perform additional post-challenge analyses using extra data, but without affecting the challenge ranking.

Submission: Entries will be submitted online via the CodaBench web platform. During the development phase, while the validation server is online, participants will receive immediate feedback on the validation data. The final evaluation will be computed on the test data submissions, and the final scores will be released after the challenge is over.

Original work, permissions: In addition, by submitting your entry into this contest, you confirm that, to the best of your knowledge: your entry is your own original work; and your entry only includes material that you own, or that you have permission to use.

5.Potential Use of Entry
Other than what is set forth below, we are not claiming any ownership rights to your entry. However, by submitting your entry, you:

Are granting us an irrevocable, worldwide right and license, in exchange for your opportunity to participate in the contest and potential prize awards, for the duration of the protection of the copyrights to:

Use, review, assess, test, and otherwise analyze results submitted or produced by your code or executable and other material submitted by you in connection with this contest and any future research or contests by the organizers;

Feature your entry and all its content in connection with the promotion of this contest in all media (now known or later developed);

Agree to sign any necessary documentation that may be required for us and our designees to make use of the rights you granted above;

Understand and acknowledge that we and other entrants may have developed or commissioned materials similar or identical to your submission, and you waive any claims you may have resulting from any similarities to your entry;

Understand that we cannot control the incoming information you will disclose to our representatives or our co-sponsor’s representatives in the course of entering, or what our representatives will remember about your entry. You also understand that we will not restrict work assignments of representatives or our co-sponsor’s representatives who have had access to your entry. By entering this contest, you agree that use of information in our representatives’ or our co-sponsor’s representatives’ unaided memories in the development or deployment of our products or services does not create liability for us under this agreement or copyright or trade secret law;

Understand that you will not receive any compensation or credit for use of your entry, other than what is described in these official rules.

If you do not want to grant us these rights to your entry, please do not enter this contest.

6.Submission of Entries
The participants will follow the instructions on the CodaBench website to submit entries.

The participants will be registered as mutually exclusive teams. Each team is allowed to submit only one single final entry. We are not responsible for entries that we do not receive for any reason, or for entries that we receive but do not work properly.

The participants must follow the instructions and the rules. We will automatically disqualify incomplete or invalid entries (e.g., incorrect submission format, missing results, or non-functional code/executables).

7.Judging the Entries
The board of NTIRE will select a panel of judges to judge the entries; all judges will be forbidden to enter the contest and will be experts in computer vision, machine learning, image processing, face recognition, or a related field, or experts in challenge organization. A list of the judges will be made available upon request. The judges will review all eligible entries received and select (three) winners for the competition based on the performance metrics on the test data. The judges will verify that the winners complied with the rules, including that they documented their method by filling out a fact sheet.

The decisions of these judges are final and binding. The distribution of prizes according to the decisions made by the judges will be made within three (3) months after completion of the last round of the contest. If we do not receive a sufficient number of entries meeting the entry requirements, we may, at our discretion based on the above criteria, not award any or all of the contest prizes below. In the event of a tie between any eligible entries, the tie will be broken by giving preference to the earliest submission, using the time stamp of the submission platform.

8.Prizes and Awards
The financial sponsors of this contest are listed on the NTIRE 2026 workshop webpage. There will be economic incentive prizes and travel grants for the winners (based on availability) to boost contest participation; these prizes will not require participants to enter into an IP agreement with any of the sponsors, to disclose algorithms, or to deliver source code to them. The participants affiliated with the industry sponsors agree to not receive any sponsored money, product, or travel grant if they are among the winners.

Incentive Prizes for the competition (tentative; the prizes depend on attracted funds from the sponsors):

1st place: 20000¥ + award certificate;

2nd place: 15000¥ + award certificate;

3rd place: 10000¥ + award certificate.

9.Other Sponsored Events
Publishing papers is optional and will not be a condition to entering the challenge or winning prizes. The top-ranking participants are invited to submit a paper following CVPR2026 author rules for peer-reviewing to the NTIRE workshop.

The results of the challenge will be published together with NTIRE 2026 workshop papers in the 2026 CVPR Workshops proceedings.

The top-ranked participants and participants contributing interesting and novel methods to the challenge will be invited to be co-authors of the challenge report paper, which will be published in the 2026 CVPR Workshops proceedings. A detailed description of the ranked solution as well as the reproducibility of the results are mandatory to be an eligible co-author.

10.Notifications
If there is any change to data, schedule, instructions of participation, or these rules, the registered participants will be notified on the competition page and/or at the email they provided during registration.

Within seven days following the determination of winners, we will send a notification to the potential winners. If the notification we send is returned as undeliverable, or you are otherwise unreachable for any reason, we may award the prize to an alternate winner, unless forbidden by applicable law.

Prizes such as money, products, or travel grants will be delivered to the registered team leader, provided that the team is not affiliated with any of the sponsors. It is up to the team to share the prize. If this person becomes unavailable for any reason, the prize will be delivered to the authorized account holder of the email address used to make the winning entry.

If you are a potential winner, we may require you to sign a declaration of eligibility, use, indemnity, and liability/publicity release and applicable tax forms. If you are a potential winner and are a minor in your place of residence, we require that your parent or legal guardian be designated as the winner, and we may require that they sign a declaration of eligibility, use, indemnity, and liability/publicity release on your behalf. If you (or your parent/legal guardian if applicable) do not sign and return these required forms within the time period listed on the winner notification message, we may disqualify you (or the designated parent/legal guardian) and select an alternate winner.