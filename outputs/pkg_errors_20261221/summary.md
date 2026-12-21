# A2 剩余错误裁剪集

- errors_with_crops.csv：**72** 行（错判 55 + 漏检 17）。
- crops/ 成功 **72**，失败 **0**。

## 按真值牌名

- 西风: 15
- 南风: 9
- 发财: 5
- 3条: 5
- 北风: 5
- 2万: 4
- 8条: 4
- 9万: 3
- 白板: 3
- 8万: 2
- 1条: 2
- 4万: 2
- 5条: 2
- 9筒: 1
- 7筒: 1
- 3万: 1
- 红中: 1
- 东风: 1
- 2筒: 1
- 1万: 1
- 7万: 1
- 1筒: 1
- 4条: 1
- 8筒: 1

## 按混淆对（真值→预测）

- 西风 → 北风: 8
- 西风 → 南风: 4
- 南风 → 3万: 4
- 3条 → 8条: 3
- 南风 → 西风: 3
- 白板 → miss: 3
- 发财 → 4条: 2
- 8条 → 1条: 2
- 1条 → 8条: 2
- 北风 → 西风: 2
- 2万 → 3万: 2
- 北风 → 东风: 2

## 按 orient / zone

- orient: 正 49、斜 10、横 9、倒 4
- zone: 中间出牌区 43、我手牌 15、下家副露带 8、我副露带 3、区域外 2、上家副露带 1

## 风牌错误 30 条 crop 清单

- wrong__f0035_0043271ms_occ__西风__pred-南风__正__1.png
- wrong__f0039_0045000ms_normal__西风__pred-南风__正__1.png
- wrong__f0060_0056466ms_occ__西风__pred-北风__正__1.png
- wrong__f0061_0056648ms_occ__西风__pred-北风__正__1.png
- wrong__f0065_0060000ms_normal__西风__pred-北风__倒__1.png
- wrong__f0068_0060750ms_rot__西风__pred-北风__正__1.png
- wrong__f0088_0067432ms_push__西风__pred-2万__正__1.png
- wrong__f0089_0067774ms_occ__西风__pred-北风__正__1.png
- wrong__f0124_0070996ms_rot__西风__pred-3万__正__1.png
- wrong__f0134_0072000ms_occ__西风__pred-南风__正__1.png
- wrong__f0162_0074500ms_push__西风__pred-南风__正__1.png
- wrong__f0181_0076000ms_rot__西风__pred-北风__斜__2.png
- wrong__f0186_0077800ms_rot__西风__pred-北风__正__1.png
- wrong__f0191_0079134ms_meld__西风__pred-北风__横__5.png
- wrong__f0273_0089761ms_crowd__南风__pred-西风__正__1.png
- wrong__f0287_0091608ms_crowd__南风__pred-西风__正__1.png
- wrong__f0287_0091608ms_crowd__北风__pred-西风__正__2.png
- wrong__f0288_0091608ms_meld__南风__pred-西风__正__1.png
- wrong__f0292_0094000ms_crowd__北风__pred-西风__正__1.png
- wrong__f0299_0097000ms_crowd__南风__pred-3万__正__1.png
- wrong__f0299_0097000ms_crowd__南风__pred-3万__正__2.png
- wrong__f0302_0120000ms_normal__南风__pred-3万__斜__3.png
- wrong__f0302_0120000ms_normal__南风__pred-3万__斜__4.png
- wrong__f0302_0120000ms_normal__北风__pred-发财__正__6.png
- wrong__f0302_0120000ms_normal__北风__pred-东风__斜__7.png
- wrong__f0303_0180000ms_normal__北风__pred-东风__横__3.png
- wrong__f0303_0180000ms_normal__东风__pred-西风__横__4.png
- missed__f0185_0077300ms_push__西风__pred-miss__正__1.png
- missed__f0292_0094000ms_crowd__南风__pred-miss__正__2.png
- missed__f0302_0120000ms_normal__南风__pred-miss__斜__9.png
