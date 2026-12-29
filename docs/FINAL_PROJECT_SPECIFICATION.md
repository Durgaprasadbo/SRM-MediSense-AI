# Final Project Specification

## Title
**Advanced MSc Data Science Capstone Project: AI-Based Healthcare Symptom Analysis, Disease Prediction, Specialist Recommendation and Doctor Appointment Management System**

## Core modules
1. Patient Management
2. Symptom Management
3. Disease Knowledge Base
4. Symptom Preprocessing
5. Multi-Model Disease Prediction
6. Prediction Evaluation and Reliability
7. Explainable AI
8. Department/Specialist Recommendation
9. AI Healthcare Chatbot
10. Doctor Directory
11. Smart Appointment Booking
12. Patient Appointment Management
13. Doctor Dashboard
14. Admin Dashboard
15. Analytics Dashboard
16. Database and Security Management

## Final flow
Patient -> symptoms + age/gender/duration -> preprocessing -> ML prediction -> top candidates + confidence -> explanation -> specialty -> doctor availability -> appointment -> database -> analytics.

## Accuracy requirement
The project must report independently measured test and cross-validation metrics. No 100% accuracy claim is permitted. Current baseline is the existing synthetic 63-disease model and should be labeled as a prototype until replaced with validated data.

## Appointment requirement
Slots are generated from OPD schedules. SQLite uses a unique constraint on doctor/date/time to prevent double booking. Production deployment should add authentication, authorization, audit logs, CSRF protection, and encrypted/secured patient data.

## Data requirement
The existing prototype has 107 symptoms, 63 diseases, 16 departments and 43 doctors. The advanced directory contains 200 synthetic specialty/service labels and 500 synthetic/demo doctors. These demo doctors are not real hospital staff and must not be presented as such.
