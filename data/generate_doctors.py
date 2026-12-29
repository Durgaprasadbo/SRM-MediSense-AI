# Regenerate the expanded synthetic specialist directory.
# IMPORTANT: doctor names, schedules and experience are synthetic placeholders.
import csv, random
random.seed(42)
DEPARTMENTS={
'General Medicine':'MD General Medicine','Pulmonology':'DM Pulmonology','Gastroenterology':'DM Gastroenterology','ENT':'MS ENT','Cardiology':'DM Cardiology','Neurology':'DM Neurology','Endocrinology':'DM Endocrinology','General Surgery':'MS General Surgery','Urology':'MCh Urology','Dermatology':'MD Dermatology','Orthopedics':'MS Orthopedics','Ophthalmology':'MS Ophthalmology','Hematology':'DM Hematology','Gynecology':'MD Gynecology','Psychiatry':'MD Psychiatry','Pediatrics':'MD Pediatrics'}
first=['Arjun','Aditya','Vivek','Rohan','Rahul','Karthik','Siddharth','Nikhil','Amit','Varun','Ravi','Manoj','Ananya','Aishwarya','Ishita','Neha','Pooja','Meera','Kavya','Shreya','Divya','Nandini','Swati','Riya']
last=['Sharma','Rao','Iyer','Nair','Menon','Reddy','Krishnan','Pillai','Das','Prasad','Kapoor','Chandra','Singh','Narayanan']
days=['Mon-Sat','Mon-Fri','Tue-Sat','Tue-Sun','Mon-Wed-Fri','Mon,Wed,Fri,Sat']; times=['08:00-11:00','09:00-12:00','09:00-13:00','10:00-13:00','11:00-14:00','13:00-16:00','14:00-17:00','15:00-18:00']
rows=[]; used=set()
for dept,qual in DEPARTMENTS.items():
  for _ in range(6):
    while True:
      name='Dr. '+random.choice(first)+' '+random.choice(last)
      if name not in used: used.add(name); break
    rows.append({'doctor_id':f'DOC{len(rows)+1:03d}','doctor_name':name,'department':dept,'qualification':qual,'years_experience':random.randint(5,22),'opd_days':random.choice(days),'opd_time':random.choice(times),'hospital':'SRM Global Hospital'})
with open('doctors.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f'Generated {len(rows)} synthetic doctors across {len(DEPARTMENTS)} departments.')
