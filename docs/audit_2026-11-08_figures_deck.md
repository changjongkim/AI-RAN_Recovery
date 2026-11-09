# 2026-11-08 그림·덱 데이터 감사 (Reverb 원고 776013a+3ae3e8f 기준)

방법: 그림 스크립트 두 개(make_paper_figures.py, make_eval_figures.py)를 build.sh 환경(RESULT_SUFFIX=_f35 N16_SUFFIX=d110_f35, nersc python 3.13)으로 다시 돌리며 savefig를 가로채 모든 축의 데이터를 덤프(스크래치에만 저장), 원고 문장·캡션·numbers.tex 매크로와 대조. 덱은 모든 장의 숫자(요지·글머리표·표·alt·노트)를 numbers.tex/numbers.json/results와 대조.

## 확인된 것
- 원고 그림 PDF 73개: 현재 스크립트·결과로 다시 만든 것과 바이트 동일(최신). TikZ 6개도 동일. numbers.tex 재생성 동일, 검사 58개 통과. NaN/inf 없음. "N×" 표시는 모두 막대 비율과 일치.
- 원고에 들어가지 않은 PDF 7개: bg_pairs_cdf, bg_pairs_loss, bg_pairs_legend, bg_tdd, eval_prb, eval_users, eval_sens_legend.

## 원고 문제 (아직 안 고침)
### A. 시간 기준 0.5 ms 불일치 (src/sim/harq_latency.py)
- 첫 L1 결과·복구 결과·복구 마감은 "샘플 도착(슬롯 끝) 후"(1.4, 7.3, 11.0 ms)로 재지만, 상향 슬롯 위치(7.5, 15.0 ms)는 첫 슬롯 시작 기준이고 재전송 복호는 slot + SLOT + L1. 표 3도 "after the slot"(1.4, 11.0)과 "retransmission slot at 15.0 ms minus the lead"를 섞음. 실시간 실행도 마감을 "arrival 후"로 정의(5.10 "deadlines of 10 ms and 9 ms after the arrival").
- 한 기준으로 맞추면: 재전송 복호는 첫 L1 결과 7.5 ms 뒤(8.0 아님), 복구 결과→마감 여유 3.2 ms(3.7 아님), D=11.0(도착 기준)이면 grant+4.0 ms가 15.0 슬롯을 놓침(D는 10.5여야 15.0 슬롯).
- 영향: MotFirstRetxMs 9.4, SensRecoveryMarginMs 3.7, 거리(km) 환산, 리드 하한, 지연 CDF의 절대 시각(재전송 사건 전부 0.5 ms 이동). 감소 배수는 대부분 그대로일 것(같은 슬롯을 고르므로)이나 재실행으로 확인 필요.
### B. 데이터와 어긋나는 문장
1. 5.6 lead "recovers the most failed TBs at every number of cells": GPU 4개 셀 4개 No Rejection 51.4 > Reverb 50.8, GPU 1개 셀 1개 Two per GPU 45.2·No Rejection 44.5 > 44.2.
2. 5.7 "small loss": 4명 재복호 28.3%(8회) → 14.2%(5회).
3. 5.10(l.281) Fig 15(d)를 들어 "at most 3.5 and 6.2 pp": 최대는 GPU 4개 셀 8개(e1_fronthaul_realtime.json)로 그림에 없음. 그림의 값은 0.98/4.78 pp(4 GPU 16셀), 1.4/6.1 pp(1 GPU 4셀).
4. 5.4 l.138 "93.3% against 83.7% after the last transmission": 그림은 xlim 40에서 잘려 91.3%로 끝남. "9.4–20.3 ms에서 최대 8.1 pp 적음"은 14.4–16.9 ms에서 Full Wait가 8.2 pp 앞선다는 점을 말하지 않음.
5. 3.1 l.26 "실패율이 상관도와 함께 오름": 스몰 셀은 13.6 → 10.1 → 7.9 → 13.3 → 31.1%(단조 아님).
6. 3.2 l.43 "true channel decodes most of the failures with two to eight antennas": 스몰 셀 4 RX 50.07%.
7. 5.5 l.163 "후보가 많을수록 Conventional 재전송 감소": 스몰 14.4 → 13.3 → 13.4 → 14.0, 매크로 16→32 후보 15.76 → 15.81.
8. 5.6 l.186 "11 ms보다 늦은 마감은 복구를 늘리지 않음": GPU 1개 12 ms 20.5 vs 20.1.
9. 5.4 l.142 AI-for-RAN 스몰 셀 "1.00× to 1.03×": 12 dB에서 0.996.
10. 5.2 l.92 "좁은 대역이 더 자주 실패": 106 PRB 20.7 vs 273 PRB 20.9, 52 PRB만 28.2.
11. 7(Design l.44)와 5.7 l.212: 설계는 "사용자 수·셀 수별로 가장 많이 복구하는 반복 수"인데 코드(users_realtime)는 세 밀도 합으로 고름 → 셀 4개에서는 6회가 더 많이 복구(5.20 vs 4.65%).
12. 작은 것: 5.7 l.210 11.2/8.7 ms(실제 11.15/8.65, 올림 반올림), Fig 12 캡션 "막대 위 숫자는 비율"인데 첫 막대 9.1은 절대값, 같은 기준선 이름이 Fig 19 "Conventional"/Fig 15(c) "No Recovery", 3.3 l.79 "one A100에서 24셀"인데 GPU 1개 곡선은 1–8셀, Fig 4(c) 실시간 NRx 1.34 ms vs 서론·표 2 "1 ms 미만"(공개값), design_deadline.tex:8 주석 6.3 ms(현재 5.9).
### C. 잘린 그림
- Fig 4(d) Every Slot 막대 5.73 ms vs ylim 5.4(make_paper_figures.py:296), Fig 6(b) GPU 수 선이 ylim 10을 19셀부터 넘음(:394), Fig 5(a)·13(a) CDF 꼬리가 xlim 40 밖(45.3, 40.3 ms; make_paper_figures.py:353, make_eval_figures.py:174).
### D. 데이터 일관성
- Fig 15(d): 11 ms 점은 시드 4개, 9·10·12·13 ms는 2개 → 같은 시드로 보면 12 ms가 11 ms보다 높음. Fig 15(a)(b): 기준선 시드 2개, Reverb 4개(가벼운 부하 차이는 시드 범위 안).
- Fig 16(e): 8·12셀의 "Reverb" 막대는 No Recovery 복사(make_eval_figures.py:768), 캡션에 없음.
- Fig 12(d): 캡션은 사용자 1–4명인데 4 RX는 2–4명뿐. 사용자 수마다 Eb/No 범위가 다름(4 RX: 6–12, 8–16, 10–18 dB) → 캡션에 없음.
- 같은 조건 다른 값(다른 실행): 매크로 4 RX 2명 K-best 38/NRx 51/실제 채널 70(Fig 12c, n5) vs 35/53/75(Fig 12d, u3n); Fig 4(a) 70 vs 4(b) 71.

## 빌드업 공백 (새 서론 이야기 기준)
- 처리량이 평가에서 주인공이 아님(5.4 셋째 문단, 5.6 마지막 문단).
- 최선 목표끼리 비교: 두 수신기 모두 목표 20%(또는 10%)에서 MCS 16(트레이스 최고)에 닿아 1.11–1.13배(SNR 14–24 dB, n6_uma_v3h_q_f35_olla.json). 원고 5.10은 상한 때문이라고 이미 씀. MCS 17 이상 트레이스가 있어야 상한 없는 비교 가능.
- 밀집(같은 SNR에서 사용자 수만 바꾼) 이득 실험 없음.

## 덱 (2026-11-08 모두 고쳐 게시)
2.4→2.5배(31.32/12.55), 서론 1 각주의 수신기 조건((b)(c) cuPHY, (d) LMMSE), 평가 2 요지에서 1.31배를 Latency-Neutral과 분리하고 SNR 조건 표시, 평가 3 alt (c) 지연 블록 수치, "가장 많이"·"L1 지연 없음" 완화, 평가 4 "조금"→28.3→14.2%, 동기 1 51%는 LMMSE 실패 기준·53%, 동기 2 50→51%, 기타 조건(매크로 셀 조건당 TB, θ 5 dB는 75% 경우, RAN 처리 40%), 서론 4 카드에 SNR 범위. 시간 기준 0.5 ms(A)는 원고와 함께 고칠 것.

## 진행 (2026-11-08 23:15, 사용자 "진행해줘")
- 결정(A): 시간 기준은 슬롯 샘플 도착(슬롯 끝). harq_latency.uplink_times를 도착 기준으로 고치고 grant 선행 3.5 ms(실시간 실행의 마감 11.0 ms = 상향 슬롯 14.5 ms − 3.5 ms와 같음; "OAI on Aerial 3 ms보다 큼"은 그대로). 실시간 실행은 다시 돌리지 않음. 대안(B: 선행 4.0 ms, 마감 10.5 ms)은 실시간 실험 전부 재실행이 필요해 택하지 않음.
- 결과: 감소 배수 그대로(2.30/1.38배), 재전송 시각만 0.5 ms 앞당김(첫 재전송 8.9 ms, p99 23.9/38.9 ms), 거리 한계 370 km(깨짐 380), Latency-Neutral 무지연 리드: DDDSU 3.5 ms, 상향 많은 패턴 4.0 ms(3.5 ms에서는 −12.1 %p 구간), 부하 서버 Latency-Neutral 부족분 3.2 → 5.5 %p(서론 문장 매크로로 바뀜). 원고 73393a8, 연구 ede5595(로컬).
- 고친 문장: B4·B5·B6·B7(각 기준선의 최선 후보 수)·B9·B10·Fig 12·16 캡션·3.3 셀 수·3.2 실시간 NRx 시간·B3(거리 최대값). 그림 축 C 4개.
- 남은 일(큐 끝나면): (1) queue의 n16/s1/n30d 시드 3·4와 n36s(4·6회 시드 2·3)가 끝나면 L 단계가 n16_summary·n36_summary를 다시 만듦 → update_numbers → 5.6 첫 문장(EvalGpuMostFromFour/One, EvalGpuLightGapMax), 마감 문장(EvalDeadlineLaterGainMax), 5.7·설계 4.2의 반복 수(EvalItersFourBest*, 셀 수별 선택) 고치기 → update_figures·build·검사·커밋 → 덱 e3·e4 그림과 평가 3·4 문장. (2) u5_uma_r4_u{1..4}_f35(같은 Eb/No 8–14 dB, 사용자 1–4명) 결과 요약·원고 5.3/덱 반영. (3) 64QAM NRx(MCS 17 이상)는 공개 가중치가 없어 학습 필요 → 사용자 결정 대기.
- 2026-11-08 사용자 결정: (b) 64QAM NRx·MCS 17 이상과 최선 목표끼리 비교(CPU 재생)는 하지 않음 — "그것보다 우리의 이점을 보여주는 게 더 맞음". 처리량은 지금처럼 목표별 결과(10% 1.31배, 1–3% 1.41–2.41배)와 상한 언급으로 둠.
