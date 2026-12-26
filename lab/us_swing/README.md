# 미국 스윙·장기 알고리즘 연구 코드
연구용 코드입니다. 여기서 고정한 규칙을 앱에서 날마다 계산하는 것은 `scanner/uspick.py`(신호 `usfeat.py`, 자료 `usdata.py`)입니다. 고정한 규칙, 시험한 것, 결과와 한계는 `NOTES.md`에 있습니다.

순서: `unlock.py`·`unmin.py`(자료 풀기) → `v3a`→`v3b`→`v3c`(없어진 회사까지 있는 가격표) → `vfeat`·`vfund`·`fixsk`(신호) → `vneut`·`pneut2`(정답) → `lab/us_dl.py`(학습) → `z7.py`(매매 규칙) → `finp`·`fint`·`fev2`(마지막 검증) → `audit`·`attr`(검산).

장기용(1~6개월 보유): `vfundc`·`mk120`(재무 신호·정답) → `l3`~`l12`(모델과 규칙) → `lev`(검증) → `laudit`(검산). 봉인 구간에서 불합격이라 앱에서는 모의로만 기록합니다.
