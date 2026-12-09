"""Render the Role C PDF from the measured core-model results."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results/core_model'; OUT=ROOT/'report/Role_C_Model_Results.pdf'
M=pd.read_csv(R/'model_metrics.csv'); meta=json.loads((R/'metadata.json').read_text()); state=pd.read_csv(R/'errors_STATE.csv'); cause=pd.read_csv(R/'errors_NWCG_GENERAL_CAUSE.csv'); counts=pd.read_csv(R/'split_counts.csv'); shap=pd.read_csv(R/'shap_xgb_weighted_d7.csv');
navy=colors.HexColor('#16354A'); teal=colors.HexColor('#147B80'); grey=colors.HexColor('#526775'); light=colors.HexColor('#EAF2F3'); ink=colors.HexColor('#24333D')
s=getSampleStyleSheet();s.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=10,leading=14,textColor=ink,spaceAfter=7));s.add(ParagraphStyle(name='HeadX',fontName='Helvetica-Bold',fontSize=14,leading=18,textColor=navy,spaceBefore=10,spaceAfter=7));s.add(ParagraphStyle(name='TitleX',fontName='Helvetica-Bold',fontSize=27,leading=31,textColor=navy,spaceAfter=9));s.add(ParagraphStyle(name='SubX',fontName='Helvetica',fontSize=11,leading=15,textColor=grey,spaceAfter=12));s.add(ParagraphStyle(name='SmallX',fontName='Helvetica',fontSize=8.5,leading=11.5,textColor=grey,spaceAfter=6));s.add(ParagraphStyle(name='CellX',fontName='Helvetica',fontSize=9,leading=11,textColor=ink));s.add(ParagraphStyle(name='CellHeadX',fontName='Helvetica-Bold',fontSize=9,leading=11,textColor=colors.white));
items=[]
def p(t,style='BodyX'):return Paragraph(t,s[style])
def add(t,style='BodyX'):items.append(p(t,style))
def h(t):add(t,'HeadX')
def table(rows,widths,highlight=None):
 data=[[p(str(v),'CellHeadX' if i==0 else 'CellX') for v in row] for i,row in enumerate(rows)]
 t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1);cmd=[('BACKGROUND',(0,0),(-1,0),navy),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,light]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#B4C5CC'))];
 if highlight:cmd.append(('BACKGROUND',(0,highlight),(-1,highlight),colors.HexColor('#D0E9E7')))
 t.setStyle(TableStyle(cmd));items.append(t);items.append(Spacer(1,7))
def pic(name,w,h):items.append(Image(str(R/name),width=w,height=h,hAlign='CENTER'))
def page(title,kicker):items.append(PageBreak());add(kicker,'SmallX');add(title,'TitleX')
def row(name,split):return M[(M.model==name)&(M.split==split)].iloc[0]
def pct(x):return f'{x*100:.2f}%'
add('ENGR 418  /  TEAM 3  /  ROLE C','SmallX');add('Wildfire size prediction: core model results','TitleX');add('Models and improvement lead: Alan | December 2026 | Research prototype','SubX')
add('<b>Executive finding.</b> Weighted nonlinear models improved macro-F1 over the majority baseline. Validation selected XGBoost (0.4620 macro-F1); its held-out macro-F1 was 0.4343. The tuned Random Forest performed similarly and slightly better on test (0.4408). Large-fire detection remains inadequate for operational use.')
h('1  |  Dataset and validation design')
add('Role A provided 274,242 fires from 11 western US states (2011–2020), with 162 cleaned columns. The response is final burned area: Small &lt;10 acres; Medium 10 to &lt;300 acres; Large ≥300 acres. The updated Role A temporal split supersedes the original project plan’s earlier year ranges and the repository’s older single-year study.')
table([['Partition','Years','Small','Medium','Large','Total']]+[[r.split.title(),y,f'{r.Small:,}',f'{r.Medium:,}',f'{r.Large:,}',f'{r.total:,}'] for (_,r),y in zip(counts.iterrows(),['2011–16','2017–18','2019–20'])],[80,75,75,75,70,85])
h('2  |  Exact CORE_20 predictors')
table([['Feature group','Approved candidate inputs'],['Remoteness / access (5)','Popo_1km, GHM, No_FireStation_10.0km, SDI, road_common_name_dis'],['Fuels / vegetation (4)','EVT, EVC, CheatGrass, NDVI-1day'],['Terrain (2)','Slope_1km, Elevation'],['Weather (4)','vpd, erc, fm100, vs'],['Context (5)','NPL, doy_sin, doy_cos, LATITUDE, LONGITUDE']],[145,375])
add('All 20 were checked against the team’s at_discovery allowlist. Final size, cause, fire year, identifiers and containment are excluded from model inputs. Data vintages and day-level weather timing are not independently verified.','SmallX')
page('Model development and selection','METHODS  /  IMPROVEMENT LADDER')
h('3  |  Preprocessing and model design')
add('Numeric values were median-imputed, adding missing-value indicators where applicable. EVT and EVC were one-hot encoded; categories occurring fewer than 100 times in training were grouped. The training-fitted transformation produced 330 columns from the original 20. No validation or test observations were used to fit the transformation. All models used seed 42.')
add('Inverse-frequency balanced weights were calculated from training only: w(c) = N / (3 × n(c)). The resulting Small / Medium / Large weights were 0.3626 / 5.5323 / 16.2564. Random Forest used class_weight="balanced"; XGBoost used equivalent per-row sample weights in the multiclass soft-probability objective.')
table([['Experiment','Configuration / purpose'],['Feature expansion','Four-leaf decision tree: VPD + NDVI-1day proxy versus same tree on CORE_20.'],['Random Forest','60 trees; depth 14 / leaf 10 and depth 20 / leaf 5; sqrt feature sampling.'],['XGBoost','120 trees / depth 5 or 160 / depth 7; learning rate 0.1; row and column sampling 0.85.'],['Decision threshold','Argmax plus Large score thresholds 0.10–0.95 in steps of 0.05; choose best validation macro-F1, then Large recall.']],[145,375])
add('Threshold rule: predict Large if its model score meets the threshold; otherwise select whichever of Small and Medium has the larger score. These weighted scores are not calibrated probabilities. The 2-feature proxy is not a faithful Coffield reproduction (different predictors, geography and class thresholds).')
h('4  |  Validation-only tuning results')
rows=[['Candidate','Macro-F1','Large recall','Large precision']]
for name,label in [('tree_2_proxy','2-feature tree'),('tree_20','20-feature tree'),('rf_unweighted','RF unweighted'),('xgb_unweighted','XGB unweighted'),('rf_weighted_d14','RF weighted depth 14'),('rf_weighted_d20','RF weighted depth 20'),('xgb_weighted_d5','XGB weighted depth 5'),('xgb_weighted_d7','XGB weighted depth 7'),('rf_selected','RF tuned, t=0.45'),('xgb_selected','XGB tuned, t=0.55')]:
 r=row(name,'validation');rows.append([label,f'{r.macro_f1:.4f}',pct(r.large_recall),pct(r.large_precision)])
table(rows,[220,100,100,100],highlight=10)
add('XGBoost wins validation by only 0.0008 macro-F1. It is retained as the preselected core model, without choosing again on the test data.','SmallX')
page('Held-out results and errors','RESULTS  /  2019–2020')
rows=[['Model','Macro-F1','Large recall','Large precision','Accuracy']]
for name,label in [('majority','Majority'),('tree_2_proxy','2-feature proxy'),('tree_20','20-feature tree'),('rf_unweighted','RF unweighted'),('xgb_unweighted','XGB unweighted'),('rf_weighted_d14','RF weighted, d14'),('xgb_weighted_d5','XGB weighted, d5'),('rf_selected','RF tuned'),('core_selected','XGB selected')]:
 r=row(name,'test');rows.append([label,f'{r.macro_f1:.4f}',pct(r.large_recall),pct(r.large_precision),pct(r.accuracy)])
table(rows,[170,83,89,89,89],highlight=9)
add('Core XGBoost improved macro-F1 by 0.1144 absolute over majority. RF led on held-out macro-F1 by 0.0065; the difference is small and no confidence intervals were estimated. The lower-depth weighted XGBoost caught more large fires (54.19%) but at only 8.05% precision.')
pic('confusion_matrix.png',300,227.6)
add('<b>Selected-model error profile:</b> 210 true Large predictions, 864 missed Large fires (297 classified Small and 567 Medium), and 1,088 false Large alerts. Of 1,298 Large predictions, 83.82% were false alarms. Overall accuracy of 78.37% is lower than majority accuracy of 92.25%, illustrating why accuracy alone is not the target metric.','SmallX')
page('SHAP and error analysis','INTERPRETATION  /  LIMITATIONS')
add('Exact XGBoost TreeSHAP was computed for 1,000 randomly sampled held-out fires (seed 42). Contributions were grouped back to the 20 original inputs before mean absolute aggregation; additivity to the raw model margins was checked. The plot refers specifically to the Large-class margin, not calibrated probability or a causal effect.')
pic('shap_xgb_weighted_d7.png',400,274.3)
add('Population within 1 km (Popo_1km, 0.558) dominated the Large-class SHAP ranking, followed by GHM (0.268), slope (0.210), VPD (0.192) and ERC (0.166). This supports Role A’s remoteness and terrain signal; the attribution does not establish direction of effect or causation.','SmallX')
h('5  |  Where did the model fail?')
table([['Group','Actual Large','Missed Large','Recall'],['California',215,202,'6.05%'],['Montana',109,100,'8.26%'],['Nevada',67,36,'46.27%'],['Washington',60,31,'48.33%'],['Natural cause',495,378,'23.64%'],['Cause unspecified',341,281,'17.60%']],[205,105,105,105])
add('State and cause differences are descriptive; small groups have unstable rates and cause labels may be assigned retrospectively. The full error CSVs also include sample sizes, false alarms and year-level metrics. Cause was not a predictor.','SmallX')
page('Conclusion and reproducibility','TAKEAWAYS  /  HANDOFF')
h('6  |  Conclusion')
add('The improvement ladder showed that simply expanding a four-leaf tree to 20 features did not improve hard-label macro-F1, although its test Large average precision increased from 0.0254 to 0.0509. The largest useful gains came from weighted nonlinear ensembles and validation-based threshold selection. Both RF and XGBoost outperformed the majority baseline on macro-F1, but the selected XGBoost missed most large fires. The test ranking also reversed the narrow validation ranking; neither model can be declared universally superior.')
add('The next experiment should predeclare a recall-oriented operating objective (e.g., a required recall at tolerable alert volume), calibrate weighted scores, and compare the 107-input and pruned-feature variants using validation only. Independent year/region testing and source-level temporal availability checks are necessary. The full-107 and pruned comparisons were outside this requested core-20 scope and were not run.')
h('7  |  Reproduce and verify')
add('From the repository root, place the supplied files in data/ and run:')
add('python -m pip install -r requirements-core-tested.txt<br/>python train_core_model.py --data data/fires_clean.parquet<br/>&nbsp;&nbsp; --policy data/column_policy.csv --output results/core_model','SmallX')
add('The script exports metrics, threshold sweep, per-class metrics, confusion matrix, precision-recall curves, grouped SHAP and state/cause/year errors. The run used Python 3.13.5, scikit-learn 1.8.0, XGBoost 3.1.3 and pandas 2.2.3. All measured metrics are from the supplied real dataset, not synthetic data.')
add('Environment limitation: PyArrow could not be installed. A narrow Snappy/Parquet v1 fallback decoded the supplied file; row counts, unique IDs, target boundaries, class/year totals, per-column missingness and unique counts were checked. A second decode was identical. Cross-engine comparison against PyArrow remains to be done. The test suite returned 49 passed and 6 setup errors due solely to unavailable Parquet support; all 3 new core-model tests passed.')
h('8  |  Sources and disclosure')
add('1. Team Wildfire Size Prediction ML Project Plan, pp. 2–5 (improvement ladder, responsibilities and deliverables).<br/>2. Role A Data Pipeline Explained, Nov 14, 2026, pp. 1, 7, 15–16 (split, core features and leakage policy).<br/>3. Pourmohamad et al. (2024), FPA FOD-Attributes, doi:10.5194/essd-16-3045-2024.<br/>4. Coffield et al. (2019), Machine learning to predict final fire size at the time of ignition (as referenced in team plan).','SmallX')
add('Generative AI assistance: ChatGPT generated code, executed the analysis and drafted this report. Team members should independently review and rerun the work, record their checks and complete their own required declaration. No GitHub push has been performed; the archive is ready for review and upload.','SmallX')

def header(c,d):
 w,h=letter;c.setFillColor(teal);c.rect(46,h-34,520,3,fill=1,stroke=0);c.setFont('Helvetica',8);c.setFillColor(grey);c.drawString(46,28,'ENGR 418 / TEAM 3   •   CORE-20 EXPERIMENT');c.drawRightString(566,28,f'{d.page}');
OUT.parent.mkdir(exist_ok=True);SimpleDocTemplate(str(OUT),pagesize=letter,leftMargin=46,rightMargin=46,topMargin=46,bottomMargin=43,title='Wildfire Size Prediction | Role C Model Results',author='ENGR 418 Team 3').build(items,onFirstPage=header,onLaterPages=header)
