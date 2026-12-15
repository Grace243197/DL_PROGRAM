// Revise the 14-slide main-branch presentation in place, retaining the supplied masters.
// Arguments: source.pptx, output.pptx, optional local presentation utility module.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {FileBlob, PresentationFile} from '@oai/artifact-tool';

const [source, output, tools] = process.argv.slice(2);
const p = await PresentationFile.importPptx(await FileBlob.load(source));
if(p.slides.items.length !== 14) throw Error("Expected the original 14 slides from 59cb8a4");
const [_,cover,question,setup,protocol,primary,gap,recall,groups,fusion,errors,shift,external,limits,end] =
  [null,...p.slides.items];
const {makeNativeBulletParagraphs,makeSpeakerNotesParagraphs} = tools
  ? await import(pathToFileURL(path.resolve(tools))) : {};
const ink='#152E46', teal='#026D73', slate='#415B70', grey='#606E7B', white='#FFFFFF';
const family='Arial';
const at=(s,i)=>s.shapes.items[i];
const headings=[];
function put(s,i,text,pt=16,opts={}) {
  const x=at(s,i);
  if(!x)throw Error('Missing text box '+i);
  if(opts.name){x.name=opts.name;headings.push(x);}
  x.text=text;
  x.text.style={typeface:family,fontSize:pt*96/72,color:opts.color??ink,bold:!!opts.bold,
    italic:!!opts.italic,alignment:opts.align??'left',verticalAlignment:'top',
    wrap:'square',autoFit:'none',insets:{left:0,top:0,bottom:0,right:0}};
  return x;
}
function points(s,i,lines,pt=15,color=ink,after=8) {
  const data=makeNativeBulletParagraphs
    ? makeNativeBulletParagraphs(lines,{marginLeftPoints:16,hangingPoints:14,spaceAfterPoints:after})
    : lines.map(run=>({runs:[{run}],paragraphStyle:{marginLeft:203200,indent:-177800,spaceAfter:100*after}}));
  data.forEach(q=>q.paragraphStyle={...q.paragraphStyle,bulletCharacter:'•',bulletSizePercent:110000});
  put(s,i,data,pt,{color});
}
function title(s,text,kicker){
  if(kicker)put(s,1,kicker,11,{color:teal,bold:true});
  put(s,2,text,30,{bold:true,name:'Title'});
}
function callout(s,i,text){put(s,i,text,16,{bold:true});}
function legend(s,i,text){put(s,i,text,11,{color:slate,italic:true});}
function notes(s,cues,sources) {
  if(makeSpeakerNotesParagraphs) s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});
  else {
    const label=run=>({runs:[{run,textStyle:{bold:true}}]});
    const item=run=>({runs:[{run}],paragraphStyle:{marginLeft:228600,indent:-114300,
      bulletCharacter:'•',spaceAfter:0}});
    const blank=()=>({runs:[{run:''}]});
    s.speakerNotes.text=[label('Notes'),...cues.map(item),blank(),blank(),
      label('Sources'),...sources.map(item)];
  }
}
function panel(s,i,str,c=teal){put(s,i,str,13,{color:c,bold:true,name:'Panel heading'});}
async function figure(s,name,alt,left,top,width) {
  const buf=await fs.readFile('figures/w16/'+name+'.png');
  const im=s.images.items[0];
  im.replace({blob:buf,contentType:'image/png',alt,fit:'contain'});
  im.frame={left,top,width,height:width*buf.readUInt32BE(20)/buf.readUInt32BE(16)};
}
function cell(t,r,c,value,pt=13,align='center'){
  t.cells.set(r,c,value);
  const x=t.getCell(r,c);
  x.text.style={typeface:family,fontSize:pt*96/72,bold:r===0||c===0,color:r===0?white:ink,alignment:align};
}
const timing=shift.duplicate(),cam=timing.duplicate(),masks=cam.duplicate();
const mainCSV='figures/source_data/Figure3_macro_f1.csv';
const paper='W18 final report, ';
const w16='reports/w16/tables/';
const w15='reports/w15/tables/';
at(cover,3).name='Title';
at(cover,4).name='Subtitle';
put(cover,8,'How well does the model recognize fatigue in a person it has never seen?',17,
    {color:'#B7E1E2',italic:true});
notes(cover,['从一段新受试者的视频开始。模型要区分清醒、低警觉和困倦。今天重点看测试对象改变后，结论会怎样变化。'],[paper+'abstract and study design.']);

title(question,'What does a near-perfect score measure?','MOTIVATION');
put(question,3,'Our comparison uses window-level Macro-F1 on UTA-RLDD',14,{color:slate,name:'Subtitle'});
points(question,7,[
 'Each five-second window inherits its video label.',
 'A random split within each person can put windows from one recording into both training and testing.',
 'The model may recognize a face or a background.',
 'Holding out people tests whether the model can generalize to new participants.'
],17);
panel(question,9,'OUR QUESTION');
put(question,10,'Can the model distinguish alert, low vigilance and drowsy states in people it has never seen?',20);
callout(question,12,'We compare two splits of the same 22,553 windows.');
notes(question,['比较时先看指标和样本单位。这里比较的是三分类窗口 Macro-F1。文献里的单帧准确率与它不能直接排序。'],[paper+'§§1 and 4, dataset and splits.']);

title(setup,'A controlled 2 × 2 comparison on frozen features','SETUP');
points(setup,6,[
 'UTA-RLDD contains 60 people and 182 videos.',
 'We sample 16 frames from each five-second window.',
 'MobileNetV3-Small produces 576 features per frame. We freeze its weights.',
 'We compare frame averaging with a causal GRU, each with and without 34 facial priors.',
 'A random forest (RF) uses only the priors.'
],16);
legend(setup,7,'The FiLM gate takes the 34 facial priors as input.');
notes(setup,['同一批窗口、同一套冻结特征。我们只改变时序聚合和是否加入先验。FiLM 在这里指先验产生的乘性门控。'],[paper+'§3, architecture and facial descriptors.','figures/Figure1_architecture.png']);

title(protocol,'The two splits test different populations','PROTOCOL');
put(protocol,3,'Both use the same encoder, window inventory and training recipe',14,{color:slate,name:'Subtitle'});
const tp=protocol.tables.items[0];
cell(tp,1,2,'70% / 15% / 15% per person and class',13);
cell(tp,4,1,'Primary evaluation',13);cell(tp,4,2,'Protocol comparison (H3)',13);
put(protocol,7,'The primary test has 3,323 windows from nine unseen people. The comparison has 3,378 windows from all 60 people.',16,{italic:true,color:slate});
callout(protocol,9,'The test sets differ, so the score gap cannot isolate identity memorization.');
notes(protocol,['主实验按人分成 42、9、9 人。对照在每个人的每类状态内打乱窗口，同一段视频可跨集合。两组测试窗口不是一一配对的。'],[paper+'§4 and Appendix B, Tables B1 and B2.']);

title(primary,'On unseen people, RF beats all four CNNs','RESULT 1');
put(primary,6,'Test Macro-F1 averages three seeds (42, 43, 44). The best CNN combines a GRU with facial priors.',16);
callout(primary,8,'RF scored 0.453 Macro-F1. The best frozen CNN scored 0.268.');
notes(primary,['只看按人划分的主实验。表中加减号表示三个种子的标准差。结论限于当前冻结骨干和训练配方。'],[paper+'§5, main comparison and per-class recall.',mainCSV]);

title(gap,'CNN scores reach 0.997–0.998 on familiar people','RESULT 2');
await figure(gap,'W16_protocol_gap','Test Macro-F1 by split for five models',235,137,810);
legend(gap,6,'Window Macro-F1, mean and standard deviation across three seeds.');
callout(gap,7,'Sharing participants across splits raised RF Macro-F1 by 0.363 and CNN Macro-F1 by 0.730 to 0.765.');
notes(gap,['同一套模型换划分后，随机森林也从 0.453 升至 0.816。受试者、视频和测试样本都发生变化，不能把全部差距归因于记住身份。'],[mainCSV,'Differences use unrounded means. Figure from figures/w16/W16_protocol_gap.pdf.']);

title(recall,'The CNNs miss most alert windows','RESULT 3');
legend(recall,6,'Each row shows the predicted labels for one true class.');
panel(recall,8,'RECALL BY CLASS');
points(recall,9,[
 'Alert recall was 0.452 for RF and 0.079–0.210 for the CNNs.',
 'Drowsy recall was 0.567 for RF and 0.213–0.371 for the CNNs.',
 'The plain GRU recalled 0.368 of low-vigilance windows, close to RF at 0.352.'
],14.5);
callout(recall,11,'With priors, GRU alert recall rose from 0.079 to 0.169 but remained below RF.');
notes(recall,['先看清醒这一行。随机森林更常把清醒错判成困倦，GRU 加先验最常判成低警觉。再看困倦一行，视觉模型也落后。'],[paper+'§5, class recall.','figures/source_data/Figure2_confusion_counts.csv']);

title(groups,'Removing head pose or mouth features hurts RF most','W15   PRIOR GROUPS');
legend(groups,6,'Change in Macro-F1 after removal, with one standard deviation across three seeds.');
points(groups,7,[
 'Removing head pose cost 0.0425 Macro-F1. Removing mouth geometry cost 0.0286.',
 'Removing eye features cost 0.0081, with a seed SD of 0.0040.',
 'Event counts scored 0.4132 alone. Removing them cost 0.0047 when other features remained.'
],15);
callout(groups,9,'Head pose accounts for 18 of 34 features. Group size matters when comparing losses.');
notes(groups,['我们用同一个种子的完整模型作为参照。只留事件组时得分最高，但删除它的损失较小，说明不同组可能携带重叠信息。'],[w15+'priors.csv, full and reduced forests.']);

title(fusion,'The GRU favors concatenation under Gaussian blur','W15   FUSION');
legend(fusion,6,'Macro-F1 difference (FiLM minus concatenation), with one paired seed SD.');
points(fusion,7,[
 'On clean inputs, FiLM led by 0.0185 with frame averaging and 0.0223 with the GRU.',
 'Under Gaussian blur, concatenation led for all three GRU seeds. The mean gap was 0.0593.',
 'FiLM adds parameters. This comparison cannot isolate the effect of the gate.'
],15);
callout(fusion,9,'We retrained these models for the comparison. The official W14 blur uses a different filter.');
notes(fusion,['右图每个点是三个种子中 FiLM 减拼接的平均分差。高斯模糊下 GRU 的均值为 −0.0593，三个种子方向一致。W14 使用运动模糊，模型和变换都不同。'],[w15+'fusion.csv and fusion_seeds.csv.']);

title(errors,'Calibration improves while predictions stay the same','W15 AND W16   CALIBRATION');
legend(errors,6,'GRU with priors made more errors than RF for eight of nine people.');
const te=errors.tables.items[0];
[100,135,132,132].forEach((width,i)=>{te.columns.get(i).width=width;});
for(const [r,values] of [[1,['CNNs','0.835–0.916','0.233–0.265','0.582–0.658']],[2,['RF','0.551','0.459','0.098']]]){
 values.forEach((v,j)=>cell(te,r,j,v,12));
}
points(errors,7,[
 'The table gives ranges across four CNNs before scaling. We average three seeds per CNN and use one RF fit.',
 'After scaling, the four mean ECE values ranged from 0.138 to 0.167. Accuracy stayed the same.'
],14.5);
callout(errors,9,'In the single-fit error audit, all five models missed the same 1,007 of 3,323 windows.');
notes(errors,['左图比较 RF 种子 44 与重训 GRU 加先验种子 42。唯一例外是 54 号，分别错了 301 和 278 个窗口。','置信度至少 0.90 的错误分别有 37 和 1,839 个。右表独立汇总三个种子，温度在验证集拟合，预测类别不变。'],[w15+'subjects.csv, errors.csv and overlap.csv.','figures/source_data/FigureW15_3_calibration.csv','experiments/w16/temperature/temperature_by_cell.csv']);

title(shift,'Visual corruption changes the predicted class mix','W14   CORRUPTION');
legend(shift,6,'Change from each model’s clean Macro-F1. Priors stay fixed.');
points(shift,7,[
 'Low light raised mean Macro-F1 by 0.040 to 0.081 across the four CNNs.',
 'With a mouth mask, the plain GRU labeled 83.0% of windows as low vigilance. The true share was 33.5%.',
 'Training on all five conditions reduced that prediction share to 26.0%.'
],15);
callout(shift,9,'A higher score on one corruption does not establish robustness across conditions.');
notes(shift,['这页使用 W14 正式实验。83.0% 和 26.0% 都是预测为低警觉的比例，分母为全部窗口。','GRU 加先验的运动模糊分差由 −0.055 变为 +0.003，但原图得分也从 0.268 降至 0.245。'],['figures/w14/corruption_main_table.csv','figures/w14/source_data/evaluation_by_seed.csv']);

title(timing,'Trained models took 4.12–5.73 ms on the GPU','W16   LATENCY');
await figure(timing,'W16_inference_time','Prepared input versus saved-window replay in milliseconds',64,214,733);
at(timing,6).position={left:72,top:519,width:710,height:51};
legend(timing,6,'Mean time for one 16-frame window. Dots show the 95th percentile.');
at(timing,7).position={left:834,top:169,width:376,height:380};
points(timing,7,[
 'Each seed-42 model processed 27 windows three times after warm-up.',
 'GPU replay took 14.93–18.19 ms including file reads and input preparation.',
 'The GRU with priors took 5.73 ms on prepared inputs and 18.19 ms on replay.'
],15);
callout(timing,9,'Both paths start with saved crops. Camera capture, decoding and the five-second wait fall outside the test.');
notes(timing,['正式权重，FP32，批量为 1。每种设置先预热 10 次，再对 27 个窗口测三轮。GPU 每次同步。','CPU 用 4 线程，模型前向 18.65–20.55 ms。GRU 加先验的 GPU 回放 P95 为 22.92 ms。','在已裁好的人脸上单独重跑关键点和先验汇总平均 94.73 ms。这段时间不能直接加到回放，也不能换算为摄像头帧率。'],[w16+'timing.csv, timing_meta.json, latency_trials.csv and landmark_replay.csv.']);

title(cam,'Three seeds agreed on 15 of 27 predicted labels','W16   GRAD-CAM');
await figure(cam,'W16_cam_grid','Mean Grad-CAM maps by true video label and four-frame block',76,194,660);
at(cam,6).position={left:76,top:517,width:674,height:55};
legend(cam,6,'Rows group windows by their video label. Each column averages four frames.');
points(cam,7,[
 'We took the first accepted window from each test video and ran the GRU with priors using seeds 42, 43 and 44.',
 'Grad-CAM explains the predicted class logit in each run.',
 'On 12 windows the target class changed across seeds, so the averages combine different predictions.'
],15);
callout(cam,9,'A 5 × 5 map provides too little detail to identify a specific facial feature.');
notes(cam,['九个人，每人三种状态。27 个不同窗口各跑 3 个训练种子，共 81 次。15 个窗口的预测类别一致，并不代表这 15 个窗口都预测正确。','每窗 16 帧共用一个归一化尺度。CPU 下，归因路径与普通推理的最大概率差为 0。'],[w16+'cam_windows.csv, cam_maps.npz and cam_meta.json.','figures/w16/W16_cam_grid.pdf']);

title(masks,'Equal-area masks reveal no consistent location effect','W16   PAIRED OCCLUSION');
await figure(masks,'W16_mask_controls','Excess confidence drop for eye and mouth masks, by participant',65,211,686);
at(masks,6).position={left:70,top:467,width:680,height:94};
legend(masks,6,'Positive values indicate a larger drop than the mean of five shifted controls.');
points(masks,7,[
 'For each window, we measured the drop in the original class probability and held the priors fixed.',
 'Eye masks averaged +3.19 percentage points of extra loss. Four of nine people had a positive value.',
 'Mouth masks averaged −7.43 percentage points. Two of nine people had a positive value.'
],15);
callout(masks,9,'We averaged the 972 masked runs within each person before comparing the nine participants.');
notes(masks,['先用原预测类别的干净概率减遮挡后概率，再减五个等面积平移对照的平均降幅。单位是百分点。','双眼 930 像素，嘴部 1,077 像素。每个窗口、种子、部位各测 6 次，合计 972 次。','嘴部为负，表示平移对照平均降得更多。部位确定后方向仍然因人而异。这项测试衡量置信度，W14 衡量 Macro-F1。'],[w16+'mask_trials.csv, mask_pairs.csv and mask_subjects.csv.']);

title(external,'The NTHU probe recalled 22.5% of drowsy frames','W16   NTHU-DDD');
panel(external,7,'FOUR-PERSON FRAME STUDY','#1B754D');
panel(external,10,'BINARY CLASSIFICATION','#A92D2D');
points(external,8,[
 'The Kaggle mirror contained 18,000 images. We retained 17,826 after face detection.',
 'We froze MobileNetV3-Small and fitted a logistic classifier on three people.',
 'Each person served once as the test subject. Inner folds selected the regularization strength.'
],15);
points(external,11,[
 'Pooled Macro-F1 was 0.481. The 95% participant bootstrap interval was 0.410–0.535.',
 'ROC AUC was 0.540. Alert recall reached 83.5%, but the classifier detected only 2,027 of 8,997 drowsy frames.',
 'The model labeled 19.6% of all frames as drowsy.'
],15);
callout(external,13,'We fitted the classifier within NTHU. Testing a UTA-trained model on the official videos remains open.');
notes(external,['逐帧 JPG 来自 001、002、005、006 四人。共剔除 174 帧。先合并四折预测得到 0.481，逐折等权平均为 0.469 ± 0.057。','UTA 每窗首个有效帧的两种标签映射结果为 0.468 和 0.438。另一个窗口平均特征实验是 0.488 和 0.451。四组对照都要与主实验分开。','NTHU 的训练折里重新拟合了分类器。没有测试从 UTA 到 NTHU 的零样本迁移，也没有用官方视频验证时序头。'],['experiments/w16/external/comparison.csv and nthu_predictions.csv.',w16+'uta_binary_summary.csv.','Kaggle mirror https://www.kaggle.com/datasets/ikhlaselhamly/nthu-ddd']);

title(limits,'The UTA test covers nine people and one frozen encoder','LIMITATIONS');
points(limits,6,[
 'Repeated analysis of the same test split makes the findings exploratory.',
 'Adjacent windows share context and inherit video labels.',
 'Three seeds measure training variation. The number of independent participants stays at nine.',
 'The gate sees only priors. Replacing them with their training means gave mixed results. We found no consistent support for H2.',
 'Temperature scaling used nine validation participants.',
 '60-fold LOSO: RF 0.451 vs visual LR 0.326; per-subject SD 0.15–0.17.'
],15);
panel(limits,8,'NEXT STEPS');
points(limits,9,[
 'Evaluate the temporal model on authorized NTHU-DDD videos.',
 'Compare a fine-tuned encoder with the frozen baseline.',
 'Test a gate that observes image quality.',
 'Measure live camera latency and validate probabilities on new participants.'
],15);
callout(limits,11,'The demo illustrates the inference pipeline. Its predictions cannot guide medical or driving decisions.');
notes(limits,['测试集被反复查看，三个种子不能增加独立受试者数量。60 折 LOSO 下 RF 0.451、视觉线性探针 0.326，逐人 SD 0.15–0.17；固定 9 人测试只是一次抽样。','门控只接收先验，真实先验减训练均值的十个条件均值在 −0.0196 到 +0.0281 之间，H2 未获稳定支持。','如演示，说明视频由测试集片段拼成，不代表现场摄像头性能。'],[paper+'§§7, 12 and 13.','figures/w14/prior_ablation_table.csv','reports/defense/demo_clip_index.json']);

put(end,3,'Testing on new people changes\nwhich model performs best',36,{color:white,bold:true,name:'Title'});
points(end,4,[
 'On unseen participants, RF reached 0.453 Macro-F1 and the best CNN reached 0.268.',
 'The GRU improved mean Macro-F1 by 0.018. The gate showed no consistent robustness gain.',
 'Temperature scaling left errors unchanged. Alert recall remains low.'
],16,white,6);
notes(end,['对新受试者，随机森林表现最好。时序建模有小幅正效应，先验门控没有稳定提升鲁棒性。后续需要新受试者和真实视频。'],[mainCSV,paper+'§§5, 7, 10 and 14.']);
for (const [index,s] of p.slides.items.entries()){
  if(index===0||index===16)continue;
  const j=(index===1||index===3)?6:5;
  put(s,j,String(index+1).padStart(2,'0'),10,{align:'right',color:grey});
}
if(p.slides.items.length!==17)throw Error('Slide count');
if(headings.some(x=>x.text.toString().trim().endsWith('.')))throw Error('Heading punctuation');
await (await PresentationFile.exportPptx(p)).save(output);
