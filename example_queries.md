# Example Queries

The database is a fixed benchmark collection of trials registered before about 2016, so matches are trials a patient could have been eligible for. Most are no longer recruiting.

## 1. Clinical Trial Matching

Paste a patient note or description. The assistant extracts the patient's age, sex and clinical information, retrieves matching trials, and checks each trial's inclusion and exclusion criteria against the patient. It returns 3 trials by default and up to 10 on request (e.g. "Find 5 trials for...").

### Patient descriptions

Patients 1 and 2 are from the [SIGIR 2016](https://doi.org/10.1145/2911451.2914672) test collection. Patients 3 and 4 are from the [TREC](https://www.trec-cds.org/) 2016 Clinical Decision Support Track and 2022 Clinical Trials Track.

**Patient 1**

```
An 85-year-old man is brought to the ER because of gradual decrease in his level of consciousness. In the last 3 days he stopped walking and eating by himself. He has had no fever, cough, rash or diarrhea. His daughter recalls that he had been involved in a car accident 3 weeks prior to his admission and had a normal head CT at that time.
```

**Patient 2**

```
A 72-year-old man complains of increasing calf pain when walking uphill. The symptoms have gradually increased over the past 3 months. The patient had an uncomplicated myocardial infarction 2 years earlier and a transient ischemic attack 6 months ago. Over the past month, his blood pressure has worsened despite previous control with diltiazem, hydrochlorothiazide, and propranolol. His is currently taking isosorbide dinitrate, hydrochlorothiazide, and aspirin. On physical examination, his blood pressure is 151/91 mm Hg, and his pulse is 67/min. There is a right carotid bruit. His lower extremities are slightly cool to the touch and have diminished pulses at the dorsalis pedis.
```

**Patient 3**

```
A 52 year-old woman with chronic obstructive pulmonary disease and breast cancer who presented to an outside hospital with shortness of breath and back pain for several weeks. Had been seen by primary care provider for the back pain and treated with pain medications. Subsequently developed rash that was thought to be zoster. In the last few days, oxygen requirement increased and she had cough, fevers and sore throat. Noted oxygen saturation of 79% with ambulation at home. At outside hospital she was diagnosed with "multi-focal pneumonia." In the process of obtaining a computerized tomography scan, contrast infiltrated her arm with skin blistering and swelling. She was treated with ceftriaxone and transferred to current hospital.
```

**Patient 4**

```
A 63-year-old man comes to the clinic for recent unintentional weight loss. The patient also has epigastric discomfort after meals. He has no known medical problems and takes no medications. His blood pressure is 130/75 and pulse rate is 88/min. He is not febrile. Upper endoscopy shows a lesion in the stomach that shows typical features of diffuse-type adenocarcinoma presenting with signet ring cells that do not form glands.
```

### Written by a patient or caregiver

The assistant can also be used by patients and their families, who describe their situation in plain language.

```
Hi, I'm a 54 year old woman and I was diagnosed with breast cancer last month. The doctor said it's hormone positive and HER2 negative. I had surgery 2 weeks ago. Are there any studies I could join?
```

```
my dad is 72 and has prostate cancer that spread to his bones. hes been on lupron and they said its not working anymore. what trials are there for him
```

### Missing age or sex

If the description leaves out the patient's age or sex, the assistant asks for it once before searching.

```
My mother has type 2 diabetes. Are there any trials for her?
```

## 2. Clinical Trial Details

Ask for a trial by its NCT number to get its current sponsor, status, phase, countries, dates, design, arm groups, interventions and primary outcomes. This works for any trial on ClinicalTrials.gov, including those outside the database.

```
Give me the details of trial NCT01624545.
```

```
What is NCT05534438 about?
```

## 3. Follow-up Questions

After a search, ask about one of the results:

```
Tell me more about the second one.
```

After viewing a trial's details, ask for its sites:

```
Where does it run?
```
