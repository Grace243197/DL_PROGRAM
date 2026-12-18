from pathlib import Path
import pymupdf as pdf
out=Path(__file__).resolve().parent
d=pdf.open(out.parent/'latex/W18_final_report.pdf')
toc=d.get_toc()
ink=(.09,.16,.23)
blue=(.04,.32,.38)

def text(x,y,s,size=11,font='helv',color=ink):
    assert p.insert_text((x,y),s,fontsize=size,fontname=font,color=color)>0
    assert x+pdf.get_text_length(s,fontname=font,fontsize=size)<578,s

def start(ver,title):
    global p,y
    p=d.new_page(width=595.28,height=841.89)
    toc.append([1,ver+'  '+title,len(d)])
    text(48,53,'SET4750G     /     FOLLOW-UP STUDY     /     '+ver,10,'hebo',blue)
    text(48,92,title,19,'hebo')
    text(48,805,'Lightweight video-based fatigue detection      /      Supplement',9)
    text(521,805,str(len(d)),10,'hebo')
    y=127

def para(s):
    global y
    line=''
    for word in s.split():
        if pdf.get_text_length(line+' '+word,fontsize=11)>493:
            text(48,y,line)
            y+=16
            line=''
        line=(line+' '+word).strip()
    text(48,y,line)
    y+=27

def sub(s):
    global y
    text(48,y,s,13,'hebo',blue)
    y+=21

def table(data,x):
    global y
    for i,row in enumerate(data.split('/')):
        if i==0:p.draw_rect((45,y-14,548,y+6),color=None,fill=(.88,.93,.94))
        for j,val in enumerate(row.split('|')):
            text(x[j],y,val,10,'hebo' if i==0 else 'helv')
        y+=21
    y+=8

def end(s):
    assert y<771,y
    text(48,768,s,9,'helv',blue)
    print(len(d),y)

start('V2','Recording similarity can explain near-perfect scores')
para('The preceding report preserves the original study. Pages 27 to 29 document subsequent exploratory analyses. We reused the original UTA cohort, so the extensions do not provide an independent confirmation of the main results.')
sub('A retrieval control without a trained fatigue head')
para('We normalized the sum of valid MobileNet frame vectors per window, averaged those vectors within each training video and retrieved the closest video by cosine similarity. Its training label became the prediction. All 182 videos occurred on both sides of the random within-person split.')
table('Protocol|Train|Test|Video hits|Macro-F1/Random within person|15,797|3,378|3,344|0.9911/Time blocks|15,721|3,455|3,353|0.9764/Blocks with 120 s gap|14,719|3,455|3,347|0.9758/Blocks with 240 s gap|10,406|3,455|3,322|0.9677/Unseen participants|15,609|3,323|N/A|0.3244',[51,242,313,383,479])
para('Blocked tests used the final 15% of each recording. We restricted training to the first 70% and removed additional windows to enforce each minimum gap. The same 3,455 windows remained in all three blocked tests. The training sets differed in size.')
sub('What the control establishes')
para('A four-minute gap left most recordings identifiable. A model could exploit the camera setup, lighting or other persistent cues. This experiment cannot isolate the cue used by the CNN or separate person identity from recording conditions.')
sub('Two changes that did not improve held-out performance')
para('Unwrapping angles reduced windows with pitch range above 300 degrees from 4,249 to 48. Mean RF Macro-F1 moved from 0.4530 to 0.4505. In a separate matched comparison using a simplified frame head, tuning the final MobileNet block reduced the three-seed mean from 0.2483 to 0.2068. We retained both negative results.')
end('Evidence     v2/retrieval.csv, v2/summary.csv and v2/README.md')
start('V3','Past facial dynamics improve cross-person prediction')
para('We derived 15 eye, mouth and yaw features every five seconds. Their means, standard deviations and maxima over the last three and twelve windows gave 105 inputs including the current values. History resets at each recording boundary or missing window. No future observation is used.')
sub('Matched tests on the same participants')
para('The short and multiscale models use the same ExtraTrees settings. Smoothing averages up to twelve random forest probability vectors. The blend equally weights the smoothed prediction and the multiscale model. The separate neural probe uses an ordinal auxiliary loss.')
table('Window Macro-F1|Fixed test|Group CV|Shuffle A|Shuffle B/Random forest, seed 42|0.4541|0.4457|0.4407|0.4653/Short ExtraTrees|0.4285|0.4354|  -|  -/Multiscale ExtraTrees|0.4573|0.4962|0.4861|0.4821/Ordinal neural probe|0.4474|0.4837|  -|  -/Smoothed forest|0.5020|0.4654|0.4633|0.4914/Equal-weight blend|0.4822|0.5049|0.5032|0.5077',[51,224,308,393,479])
para('The fixed test holds out nine people. Each five-fold analysis pools one out-of-fold prediction per window across all 60 people. Shuffles A and B assign participants using seeds 2027 and 2028. A dash means the comparison was not run. The original report averages three RF seeds.')
sub('The gain depends on the class')
para('In the main group folds the blend raised alert recall from 49.2% to 65.8% and drowsy recall from 51.6% to 58.5%. Low-vigilance recall fell from 33.7% to 30.2%. On the fixed test, smoothing alone scored higher than the blend.')
sub('How much evidence supports the change?')
para('A paired participant bootstrap with 5,000 draws gave a 95% interval of +0.0291 to +0.0882 for the pooled Macro-F1 change versus RF. The fixed-test interval spanned zero (-0.0717 to +0.1249). These intervals condition on fitted models. We added smoothing and blending after inspecting first-round results. All partitions reuse one cohort.')
end('Evidence     v3/summary.csv, v3/repeat.csv and v3/pred_cv.csv')
start('V4','A low false-alarm target leaves many missed windows')
para('We treated drowsy as positive and chose a threshold per run allowing at most 5% false positives among validation negatives. We froze each threshold before scoring the test set. PR-AUC uses trapezoidal integration. Rates count windows, not alarms per hour.')
table('Model|PR-AUC|Test FPR|Drowsy recall/Random forest|0.4720|7.36%|16.97%/Frame|0.3243|2.34%|3.39%/Frame with priors|0.2904|3.44%|1.08%/GRU|0.3395|0.63%|1.08%/GRU with priors|0.3446|1.30%|3.09%/V3 blend|0.6214|2.89%|23.29%',[51,270,357,453])
para('The first five rows average three seeds. The CNNs use W14 clean retraining runs verified against their logs. The V3 blend uses seed 42. At threshold 0.51463244 it flagged 259 of 1,112 drowsy windows, missed 853 and raised 64 false positives among 2,211 negatives.')
sub('A successful landmark fit can still shift facial measurements')
para('We reran MediaPipe on 81 aligned windows from 27 videos. It returned a face for all 1,296 frames per condition. Motion blur shifted eye aspect ratio by 0.0984 on average and mouth masking shifted mouth aspect ratio by 0.0909 in absolute terms. The mean gate stayed at 0.58535 with clean priors. Recomputing priors changed the gate without establishing visual quality adaptation. These selected crops exclude upstream detection failures.')
sub('Direct transfer to NTHU images')
para('We froze the UTA Frame classifier, used one image per sequence and compared alert and drowsy logits at a fixed 0.5 threshold. Across 17,826 detected images from four people, mean binary Macro-F1 was 0.3923 and drowsy recall was 8.13%. The earlier 0.481 probe fitted its classifier within NTHU. Neither experiment assesses the official video protocol.')
sub('Inference scope')
para('With precomputed inputs, CPU blend inference averaged 19.73 ms per window. W14 CNNs used 33.36 to 35.24 MiB peak allocated GPU tensor memory. Decoding, landmark extraction and collection time are additional. The prototype is unsuitable for driving safety decisions.')
end('Evidence     v4/operating_points.csv, drift.csv, mechanism.csv, external.csv and bench.csv')
d.set_toc(toc)
d.save(out/'SET4750G_Final.pdf',deflate=True)
for i in range(26,29):
    d[i].get_pixmap(matrix=pdf.Matrix(.72,.72)).save(out/f'check{i}.png')
