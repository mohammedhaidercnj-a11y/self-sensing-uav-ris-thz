# One Subspace for Two Motions: Self-Sensing UAV-Mounted RIS for Terahertz Vehicular Links — كود المحاكاة

**الكود:** متاح للعموم في https://github.com/mohammedhaidercnj-a11y/self-sensing-uav-ris-thz. نسخة إنجليزية من هذا الدليل في `README_EN.md`.

## محتويات المجلد

| المجلد | المحتوى |
|---|---|
| `code/selfsense/` | مكتبة المحاكاة: الهندسة، القناة الكروية الدقيقة، الحساسيات، المجسّات أحادية البت، معلومات فيشر |
| `code/experiments/` | سكربت لكل تجربة (الجدول أدناه) وسكربتات الأشكال |
| `code/tests/` | فحص النظرية 2 (قيمة κ) — يفشل إن كانت النظرية خاطئة |
| `results/` | ملفات CSV الناتجة (و NPZ لتوزيعات E12) |
| `figures/` | الأشكال PDF (للورقة) و PNG (للعرض) |
| `docs/proof_notes.md` | حالة كل نتيجة تحليلية: فرضياتها، برهانها، والسكربت الذي يتحقق منها |

## التشغيل

```bash
cd code
pip install -r requirements.txt
python run_all.py          # 10-12 ساعة تقريبًا على معالجين
```

E5 يحتاج بيانات LIVE-RIS: نزّل `risdataset.zip` من Zenodo (السجل 23011126) وفكّه في `data/risdataset`.
البذور العشوائية والإعدادات في القسم الأخير من `README_EN.md`.

## من أين يأتي كل شكل وجدول

| في الورقة | السكربت | الناتج |
|---|---|---|
| الشكل 1 (نموذج النظام) | `experiments/fig_system.tex` (TikZ)، يُجمَّع بـ `fig_system.py` | `figures/fig_loop.pdf/.png` |
| جدول الوسائط، جدول المقارنة مع [17] | نص الورقة | — |
| جدول مسافة الانحناء (القضية 1) | `e1b_curvature.py`, `e1c_curvature_wide.py` | `e1b_lmax.csv`, `e1b_curvature.csv`, `e1c_curvature_wide.csv` |
| شكل التوحيد (E1) | `e1_unification.py` ثم `make_figures.py` | `e1_unification.csv`, `fig_e1_unification` |
| جدول arctan | `e2b_robust.py` | `e2b_robust.csv` |
| جدول κ وشكل كفاءة فيشر وشكل الثنائية (E2) | `e2_duality.py`, `tests/test_kappa.py` | `e2_duality.csv`, `fig_e2_kappa`, `fig_e2_duality` |
| جدول مصفوفة فيشر الكاملة (E2c) | `e2c_full_fim.py` | `e2c_full_fim.csv` |
| أرقام القضية 2 (E2d) | `e2d_nuisance.py`, `e2d_wide.py` | `e2d_nuisance.csv`, `e2d_threshold.csv`, `e2d_wide.csv` |
| جدول E3 وشكلا التتبع والكفاءة | `e3_tracking.py` | `e3_tracking.csv`, `fig_e3_tracking`, `fig_e3_efficiency` |
| جدول المستشعرات | `e3b_imu_sweep.py`, `e3c_gnss_sweep.py` | `e3b_*.csv`, `e3c_*.csv` |
| شكل معدل الاستشعار (E4) | `e4_sensing_rate.py` | `e4_sensing_rate.csv`, `fig_e4_rate` |
| جدول E5 وشكل الرحلات | `e5_flight_replay.py` ثم `e5_flight_stats.py` | `e5_flight_replay.csv`, `e5_per_window.csv`, `e5_flight_stats.csv`, `e5_frame_check.csv`, `fig_e5_flights` |
| جدول العتاد والتأخير (E6) | `e6_hardware.py` | `e6_hardware.csv` |
| E7، E8، E9 | `e7_geometries.py`, `e8_snr_sweep.py`, `e9_large_ris.py` | CSV بالاسم نفسه |
| جدول العيوب (E10) | `e10_impairments.py` | `e10_impairments.csv` |
| جدول السيارة (E11) | `e11_vehicle.py` | `e11_vehicle.csv` |
| جداول E12 الثلاثة وشكلها | `e12_integrated.py main|sweeps|latency|stress|reappear|reappear2|design|design2` | `e12_main.csv`, `e12_sweeps.csv`, `e12_latency.csv`, `e12_stress.csv`, `e12_reappear*.csv`, `e12_design*.csv`, `e12_main_trials.npz`, `fig_e12_integrated` |
| جدول EKF في E12 (`tab:ekf12`) | `e12_integrated.py ekftune|ekf|ekf2|ekf3` | `e12_ekftune.csv`, `e12_ekf.csv`, `e12_ekf2.csv`, `e12_ekf3.csv` |
| أعمدة EKF في جدول E8 (`tab:snr`) | `e8b_ekf_snr.py tune` ثم `e8b_ekf_snr.py main 1.0` | `e8b_ekf_tune.csv`, `e8b_ekf_main.csv` |
| صلاحية B و G مع إزاحة المستخدم (A6) (الجدول tab:e1d في الملحق D) | `e1d_b_validity.py` | `e1d_b_validity.csv` |
| جدول المراجعة في E12 (`tab:rev`): بحث الكتاب الرمزي الهرمي، الحلقة المتكيّفة + EKF، SNR منخفض | `e12_integrated.py rev i` لكل i من 0 إلى 6 (تعمل بالتوازي) | `e12_rev_<i>.csv`, `e12_rev_<i>_trials.npz` |
| E13 في الورقة (`tab:vib`): اهتزاز المراوح، الارتعاش المحدود (OU)، بحث الكتاب الرمزي | `e13_vibration.py vib|ou|hbt|harm` | `e13_vib.csv`, `e13_ou.csv`, `e13_hbt.csv`, `e13_harm.csv` |
| **المراجعة 3:** E2f مع زوج الحزم المطابق للحزمة الفعلية (E16) والشكل `fig_e2f_energy` | `e16_abp_matched.py` (+ `selfsense/abp.py`) | `e16_abp_matched.csv` |
| **المراجعة 4:** E16b — طاقة الشرائح الإضافية فقط حين تُستعمل $y_0$ مرجعًا لفك التعديل (أرقام في النص) | `e16b_extra_slots.py` | `e16b_extra_slots.csv` |
| **المراجعة 3:** أعمدة "ABP, matched" في جدول `tab:rev` | `e12_integrated.py matched i` لكل i من 0 إلى 6 | `e12_matched_<i>.csv` |
| **المراجعة 3:** E3d — ميزانية الوصلة لكل سطح والفترة المثلى τ* (أرقام في النص) | `e3d_linkbudget.py i` لكل i من 0 إلى 8 | `e3d_linkbudget_<i>.csv` |
| **المراجعة 3–4:** E14 — مسارات التجاوز الفيزيائية، قيمة الطائرة، خطأ توجيه الهوائي، وحجم السطح (الجدول 10 (a)–(d)؛ الجزء (b) مسح أرضية نمط الهوائي 20–40 dB في `e14_floor.csv`، المراجعة 5) | `e14_link_physics.py` | `e14_bypass_paths.csv`, `e14_value_uav.csv`, `e14_pointing.csv`, `e14_ris_size.csv` |
| **المراجعة 4:** E17 — الطائرة مسارًا احتياطيًا تحت حجب متقطع، مع إعادة اكتساب شاملة وهرمية (الجدول 11) | `e17_blockage_standby.py` | `e17_blockage.csv` |
| **المراجعة 3:** E15 — النطاق العريض وانحراف الحزمة حتى 10 GHz | `e15_wideband.py i` لكل i من 0 إلى 4 | `e15_wideband_<i>.csv` |
| **المراجعة 3:** إحصاءات كل رحلة من LIVE-RIS (أرقام في النص) | `e5c_flight_table.py <مسار risdataset>` | `e5c_flight_table.csv` |

## أهم النتائج (ضمن إعدادات المحاكاة المدروسة)

- **المراجعة 3 (زوج الحزم المطابق):** حين تُعكس نسبة القدرة على الحزمة الفعلية بدل نموذج الحزمة الغاوسية يصبح زوج الحزم مساويًا للمجس (0.80–0.94 من طاقته) لكل وحدة طاقة؛ فالفرق 1.8–2.9 السابق كان من خطأ النموذج. يبقى فشل المقارنات القدرية مع مسار التجاوز (13–42%).
- **بعد المراجعة:** بحث الكتاب الرمزي الهرمي وتتبع ABP على الفضاء الجزئي نفسه يضاهيان طريقتنا عند SNR عالٍ (التكلفة الكبيرة 46% تخص التحديث الشامل فقط)؛ لكنهما يفشلان مع مسار تجاوز عند K = 5 dB (31–42% انقطاع مقابل صفر) ويتدهوران أولًا عند −5 dB (10–32% مقابل 0.02% للحلقة المتكيّفة مع EKF). الاهتزاز الأسرع من 0.3/τ لا تتبعه الحلقة، وصيغة مغلقة تتنبأ بخسارته ضمن 0.01–0.05 dB.

- **E1 والقضية 1:** حركة المستخدم العرضية واهتزاز الطائرة في الفضاء الجزئي نفسه؛ صيغة مغلقة لخطأ الانحناء تطابق القناة الدقيقة (0.84–1.05) للخطوات حتى 1% من المسافة في 4950 حالة.
- **النظرية 2:** κ بين 4/3 و3/2 حسب اتجاه الميل؛ المقدّر يبلغ 0.97–1.02 من الحد.
- **القضية 2:** مع مسار خارج السطح تصبح معلومات الـ3 مجسات شاذة؛ النسخة المتعاكسة تعطي ضعفها بالضبط؛ عتبة الانتقال = ضجيج فتحة واحدة (34.0 dB هنا).
- **E5 (بعد تصحيح الإحداثيات):** لا انقطاع في أي من الرحلات الـ18 لطريقتنا (حد أعلى دقيق 18.5% على مستوى الرحلة)؛ المستشعرات 21–24% لسطح 48×48.
- **E12:** في 1440 تجربة (سيارة 10–30 m/s مع كل العيوب ومسار تجاوز) لم يُرصد انقطاع للحلقة المتكيّفة (حد 3.0% لكل تجربة)، وكفاءتها الصافية 99.0–99.5% من المرجع المثالي. مرشّح EKF على الفتحات الثلاث نفسها لا يزيل انحياز مسار التجاوز (E12)، لكنه يمدّ عمل الحلقة إلى −10 dB للمستخدم الماشي (E8). حدودها: يجب أن يبقى مسار التجاوز متماسكًا عبر فتحتين (دوبلر نسبي أقل من نحو 100 kHz مع فتحات 1 µs)، ويجب طرح التصحيحات الجارية عندما يتجاوز التأخير فترة الاستشعار.

---

## English summary

Simulation code for *One Subspace for Two Motions: Self-Sensing UAV-Mounted RIS for Terahertz Vehicular Links* (Vehicular Communications). Run `python run_all.py` from `code/`; the table above maps every figure and table to its script and output file; seeds and settings are listed in the last section of `README_EN.md`.
