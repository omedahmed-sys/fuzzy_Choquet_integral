# Provenance audit: Kaggle 'student classification' file vs UCI #856

UCI original and headed Kaggle mirror hold identical values: **True**

| Kaggle column | Best-matching UCI column (position) | Purity | Runner-up (purity) | Column the name claims | Purity of claimed | 95% chance level |
|---|---|---|---|---|---|---|
| Student_Age | Student Age (1) | 0.621 | COURSE ID (0.490) | — | nan | nan |
| Sex | Sex (2) | 1.000 | COURSE ID (0.800) | — | nan | nan |
| High_School_Type | Graduated high-school type (3) | 1.000 | Motherâs education (0.724) | — | nan | nan |
| Scholarship | Scholarship type (4) | 1.000 | COURSE ID (0.648) | — | nan | nan |
| Additional_Work | Additional work (5) | 1.000 | Student Age (0.690) | — | nan | nan |
| Sports_activity | Regular artistic or sports activity (6) | 1.000 | COURSE ID (0.683) | — | nan | nan |
| Transportation | Do you have a partner (7) | 1.000 | Transportation to the univer (0.641) | Transportation to the university | 0.641 | 0.621 |
| Weekly_Study_Hours | Total salary if available (8) | 1.000 | Scholarship type (0.655) | Weekly study hours | 0.641 | 0.655 |
| Attendance | Transportation to the university (9) | 1.000 | Accommodation type in Cyprus (0.717) | Attendance to classes | 0.676 | 0.676 |
| Reading | Accommodation type in Cyprus (10) | 1.000 | Transportation to the univer (0.717) | Reading frequency | 0.552 | 0.586 |
| Notes | Motherâs education (11) | 1.000 | GRADE (0.621) | Taking notes in classes | 0.545 | 0.579 |
| Listening_in_Class | Fatherâs education  (12) | 1.000 | Motherâs education (0.648) | Listening in classes | 0.552 | 0.586 |
| Project_work | Number of sisters/brothers (13) | 1.000 | Motherâs occupation (0.697) | Impact of your projects/activities on yo | 0.552 | 0.552 |
| Grade | GRADE (32) | 1.000 | COURSE ID (0.414) | — | nan | nan |

## Value maps (UCI code -> Kaggle label: count)

- **Student_Age** <- *Student Age*: {'1': {'18': 65}, '2': {'19': 17, '20': 15, '21': 21, '22': 17}, '3': {'23': 1, '24': 4, '25': 3, '26': 2}}
- **Sex** <- *Sex*: {'1': {'Female': 58}, '2': {'Male': 87}}
- **High_School_Type** <- *Graduated high-school type*: {'1': {'Private': 25}, '2': {'State': 103}, '3': {'Other': 17}}
- **Scholarship** <- *Scholarship type*: {'1': {'NA': 1}, '2': {'25%': 3}, '3': {'50%': 76}, '4': {'75%': 42}, '5': {'100%': 23}}
- **Additional_Work** <- *Additional work*: {'1': {'Yes': 49}, '2': {'No': 96}}
- **Sports_activity** <- *Regular artistic or sports activity*: {'1': {'Yes': 58}, '2': {'No': 87}}
- **Transportation** <- *Do you have a partner*: {'1': {'Bus': 61}, '2': {'Private': 84}}
- **Weekly_Study_Hours** <- *Total salary if available*: {'1': {'0': 93}, '2': {'2': 27}, '3': {'12': 16}, '4': {'8': 4}, '5': {'12': 5}}
- **Attendance** <- *Transportation to the university*: {'1': {'Always': 98}, '2': {'Sometimes': 25}, '3': {'3': 1}, '4': {'Never': 21}}
- **Reading** <- *Accommodation type in Cyprus*: {'1': {'Yes': 68}, '2': {'No': 49}, '3': {'No': 27}, '4': {'Yes': 1}}
- **Notes** <- *Motherâs education*: {'1': {'Yes': 54}, '2': {'No': 27}, '3': {'No': 39}, '4': {'Yes': 21}, '5': {'Yes': 2}, '6': {'6': 2}}
- **Listening_in_Class** <- *Fatherâs education *: {'1': {'Yes': 29}, '2': {'No': 36}, '3': {'Yes': 46}, '4': {'No': 28}, '5': {'No': 5}, '6': {'6': 1}}
- **Project_work** <- *Number of sisters/brothers*: {'1': {'Yes': 27}, '2': {'Yes': 45}, '3': {'No': 26}, '4': {'No': 23}, '5': {'No': 24}}
- **Grade** <- *GRADE*: {'0': {'Fail': 8}, '1': {'AA': 35}, '2': {'BA': 24}, '3': {'BB': 21}, '4': {'CB': 10}, '5': {'CC': 17}, '6': {'DC': 13}, '7': {'DD': 17}}

## Grade scale

- UCI code -> Kaggle label: {'0': {'Fail': 8}, '1': {'AA': 35}, '2': {'BA': 24}, '3': {'BB': 21}, '4': {'CB': 10}, '5': {'CC': 17}, '6': {'DC': 13}, '7': {'DD': 17}}
- UCI documentation: 0: Fail, 1: DD, 2: DC, 3: CC, 4: CB, 5: BB, 6: BA, 7: AA
- Spearman(GRADE, last-semester GPA) = 0.351 (p = 1.52e-05); excluding Fail: 0.309 (p = 2.36e-04)
- Spearman(GRADE, expected GPA) = 0.272 (p = 9.36e-04)