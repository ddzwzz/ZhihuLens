#!/usr/bin/env python3
"""
将 Teacher 大模型（当前由 Antigravity 产出）的 12 条高质量黄金标注与 raw_samples.jsonl 对齐，
严格校验 Schema 合法性后，生成：
1. data/gold_annotated.jsonl     —— 原始样本 + 结构化精细 Tag（供定向群体检索与简并演示）
2. data/gold_sft_chatml.jsonl    —— ChatML 格式小模型 SFT 训练集（8条种子集）
3. data/eval_set_chatml.jsonl    —— ChatML 格式固定评测集（4条，跨4领域）
"""
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "你是知乎问答「回答者 × 观点 × 评论」正交精细打标引擎。"
    "请根据输入的知乎回答/文章、作者简介、认证、赞评数据及精选评论，"
    "严格输出一个可溯源、各维度正交的 JSON 对象，包含 author_profile、content_analysis、"
    "comment_crosscheck、persona_query_index 四个顶级字段。禁止脑补未提及的人物背景，只输出合法 JSON。"
)


def format_user_input(rec: dict) -> str:
    comments_str = (
        "\n".join(f"- {c}" for c in rec["top_comments"])
        if rec.get("top_comments")
        else "（无精选评论）"
    )
    target_line = f"【立场锚定宾语】{rec['stance_target']}\n" if rec.get("stance_target") else ""
    return (
        f"【问题/标题】{rec['title']}\n"
        f"{target_line}"
        f"【类型】{rec['content_type']} | 【发布/编辑】{rec['create_date']} / {rec['edit_date']}\n"
        f"【作者】{rec['author_name']} | 【官方认证】{rec['author_badge_text'] or '无'} | 【权威度】{rec['authority_level']}\n"
        f"【作者简介】{rec['author_headline'] or '无'}\n"
        f"【互动】赞同 {rec['vote_up_count']} / 评论 {rec['comment_count']}\n"
        f"【正文】\n{rec['content_text']}\n"
        f"【精选评论】\n{comments_str}"
    )


GOLD_ANNOTATIONS = {
    "Answer_-3591006577960633538": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "无认证但有硬核实测",
            "interest_bias": "相对中立",
            "experience_depth": "明确一手亲历",
            "demographics_and_context": ["蔚来ES8车主", "曾有13年旧油车", "拥有家充条件", "租赁车位"],
            "topic_facets": [
                {"axis": "持有车型", "value": "蔚来ES8（纯电/高电耗）"},
                {"axis": "补能条件", "value": "有家充+换电+社会桩"},
                {"axis": "用车场景", "value": "日常通勤30km+周末周边游"},
                {"axis": "换车背景", "value": "油车转电车"}
            ],
            "persona_evidence": "自述以电老虎蔚来ES8举例，列出家充/换电/新车9000元保险明细，并与此前13年旧油车2万/年账单对比。"
        },
        "content_analysis": {
            "stance": "明确支持/推荐",
            "conditions": ["日常通勤与周末短途为主", "具备家充或便捷换电条件"],
            "evidence_type": ["一手账单/量化数据", "个人经历/个案叙述"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 2,
            "info_density": 5,
            "one_line_summary": "蔚来ES8车主通过油电年度细账对比认为，日常通勤加周末出游无脑选电车，连新车高保费在内年成本仍比旧油车省约7000元。",
            "atomic_claims": [
                {"aspect": "续航与补能频率", "claim": "高电耗电车11月92%电量通勤可跑400+km，日通勤30km约10-13天充换电一次", "polarity": "正面"},
                {"aspect": "用车成本", "claim": "家充月通勤电费可控制在100元以内（约1000km），电车含9000元新车险年总成本约1.3万，低于旧油车约2万", "polarity": "正面"},
                {"aspect": "使用习惯变化", "claim": "电费极低会显著提高用车频次，短途买菜也愿意开车", "polarity": "中性/条件"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "暂无评论",
            "vote_comment_ratio_hint": "低互动冷门",
            "comment_delta": [],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "有家充与旧油车对比账单的蔚来ES8真实车主",
            "searchable_tags": ["蔚来车主", "纯电车主", "有家充", "油转电", "日常通勤", "一线亲历者", "一手账单", "明确支持"]
        }
    },
    "Answer_8140513358128798300": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "无认证但有硬核实测",
            "interest_bias": "维权/避雷吐槽",
            "experience_depth": "长期重度/多轮追更",
            "demographics_and_context": ["长城欧拉车主", "家庭已有两部日产油车", "已婚有家人", "30万内车多款试驾经验"],
            "topic_facets": [
                {"axis": "持有车型", "value": "长城欧拉（纯电）"},
                {"axis": "用车强度", "value": "重度通勤（年跑3万公里+）"},
                {"axis": "家庭车辆结构", "value": "多车家庭（2油+1电）"},
                {"axis": "追更周期", "value": "2020年至2026年多年追更"}
            ],
            "persona_evidence": "2020年原答自述长城欧拉车主、年跑3万km、家里已有两台日产油车；2022年及后续多次追更吐槽欧拉锁快充不赔偿。"
        },
        "content_analysis": {
            "stance": "有条件支持",
            "conditions": ["避开锁电/售后差的无良车企", "年里程高（>2万km）或日常路线固定", "具备私人充电桩且电池温控/快充可靠"],
            "evidence_type": ["长期实测/追更对比", "个人经历/个案叙述"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 3,
            "info_density": 5,
            "one_line_summary": "年跑3万公里的多年电车老车主肯定纯电低成本与第一辆车可行性，但结合自身遭锁快充经历警告避坑无良车企，并强调家充与高低温快充能力。",
            "atomic_claims": [
                {"aspect": "车企与售后风险", "claim": "长城欧拉存在限制快充导致充电时间延长2-3倍且不赔偿的问题，买电车需避坑无良车企", "polarity": "负面"},
                {"aspect": "适用人群门槛", "claim": "年里程超2万km、路线固定者适合纯电；10公里内低频代步买油车更保值省心", "polarity": "中性/条件"},
                {"aspect": "购车形态演进", "claim": "2022年后修正观点：即便家庭第一部车也适合纯电，不推荐贵几万且结构复杂的混动", "polarity": "正面"},
                {"aspect": "核心选购指标", "claim": "选纯电关键看高低温电池温控与快充速度及私人充电桩，而非盲目追求超高续航", "polarity": "中性/条件"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "同经历交叉印证",
            "vote_comment_ratio_hint": "高赞认同型",
            "comment_delta": ["同款欧拉iQ车主实测4年多14.5万公里后快充上限仅剩36度电，印证电池快充衰减/限制问题"],
            "credibility_adjustment": "增强可信"
        },
        "persona_query_index": {
            "persona_label": "年跑3万km且多次追更的长城欧拉长期重度车主",
            "searchable_tags": ["长期车主", "重度通勤", "长城欧拉", "多车家庭", "有家充", "维权避雷", "多年追更", "有条件支持", "评论印证"]
        }
    },
    "Answer_-4296399815111377291": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "跨领域认证",
            "interest_bias": "相对中立",
            "experience_depth": "明确一手亲历",
            "demographics_and_context": ["华南农业大学食品安全与营养硕士", "已有电车驾驶体验", "关注10-20万级性价比"],
            "topic_facets": [
                {"axis": "关注重心", "value": "驾驶平顺性/科技配置/舒适度"},
                {"axis": "能源成本敏感度", "value": "低（即便加收里程税仍选电车）"},
                {"axis": "认证匹配度", "value": "跨界学历认证（非汽车专业）"}
            ],
            "persona_evidence": "官方认证为「华南农业大学 食品安全与营养硕士」（与汽车跨界），正文称「现在让我去开油车是很抗拒的」。"
        },
        "content_analysis": {
            "stance": "明确支持/推荐",
            "conditions": ["电池安全性满足个人底线"],
            "evidence_type": ["个人经历/个案叙述", "类比推理/主观判断"],
            "content_authenticity": "常规个人观点",
            "emotion_level": 2,
            "info_density": 3,
            "one_line_summary": "跨界硕士答主认为即便电车征收里程税拉平油电成本，凭平顺静谧与十几二十万即可享有的高阶科技舒适配置，依然会选电车。",
            "atomic_claims": [
                {"aspect": "产品体验优势", "claim": "电车除省钱外，平顺、安静、无汽油味及零重力座椅/智驾/外放电等配置已形成代际体验优势", "polarity": "正面"},
                {"aspect": "价格与产业链", "claim": "国内完整产业链让十几二十万即可买到过去油车几十万才有的享受配置", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "暂无评论",
            "vote_comment_ratio_hint": "低互动冷门",
            "comment_delta": [],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "看重舒适与科技配置的跨界硕士电车体验派",
            "searchable_tags": ["跨界认证", "高校硕士", "体验派", "不唯省钱论", "10-20万预算", "明确支持"]
        }
    },
    "Article_2788964853757544907": {
        "author_profile": {
            "role_type": "自媒体/测评/营销号",
            "domain_fit": "无背景泛谈",
            "interest_bias": "利益相关/软文引流嫌疑",
            "experience_depth": "参数搬运/云评测",
            "demographics_and_context": ["公众号主理人", "泛数码好物盘点博主"],
            "topic_facets": [
                {"axis": "内容形态", "value": "10万内电车榜单推荐"},
                {"axis": "信源特征", "value": "跨领域数码号搬运官方配置参数"}
            ],
            "persona_evidence": "简介明确写「公众号【阿毛评测】，数码评测，好物盘点！数码手机评测」，正文全为厂商参数与销量话术，无实际试驾或长期用车体验。"
        },
        "content_analysis": {
            "stance": "明确支持/推荐",
            "conditions": ["10万以内代步通勤预算"],
            "evidence_type": ["参数罗列/资料汇总"],
            "content_authenticity": "模板化/参数搬运/软文感",
            "emotion_level": 1,
            "info_density": 2,
            "one_line_summary": "泛数码盘点号罗列长安启源Q05、零跑A10等10万内电车官方续航与智驾参数，主打高配置性价比推荐，但未提及任何真实缺点。",
            "atomic_claims": [
                {"aspect": "低价高配趋势", "claim": "10万以内纯电车型已普遍给到500km级CLTC续航，部分高配下放激光雷达与高阶智驾芯片", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "质疑打脸/明显反驳",
            "vote_comment_ratio_hint": "低互动冷门",
            "comment_delta": ["评论直接揭露所推3款车型的明显缺陷：第一款会锁电、第二款会掉后备箱、第三款仍用初代刀片电池技术落后"],
            "credibility_adjustment": "提示核查/降权"
        },
        "persona_query_index": {
            "persona_label": "参数搬运型泛数码评测号（评论区指出所推车型存在锁电等硬伤）",
            "searchable_tags": ["自媒体营销号", "云评测", "参数搬运", "10万内预算", "评论打脸", "提示降权"]
        }
    },
    "Answer_7424191647921950880": {
        "author_profile": {
            "role_type": "旁观者/吃瓜路人",
            "domain_fit": "无背景泛谈",
            "interest_bias": "品牌/阵营拥趸",
            "experience_depth": "无实证信息",
            "demographics_and_context": ["关注上海绿牌政策"],
            "topic_facets": [
                {"axis": "地域场景", "value": "上海拍牌/绿牌政策"},
                {"axis": "品牌倾向", "value": "强烈推崇比亚迪系（bxd）"}
            ],
            "persona_evidence": "未披露自身持车或实测数据，直接称买油车「智商堪忧」并口号式推荐「买车就买bxd，回家过年老乡夸」。"
        },
        "content_analysis": {
            "stance": "明确支持/推荐",
            "conditions": ["上海等限牌城市看重绿牌政策红利"],
            "evidence_type": ["纯情绪输出", "类比推理/主观判断"],
            "content_authenticity": "常规个人观点",
            "emotion_level": 5,
            "info_density": 1,
            "one_line_summary": "情绪化强烈唱多电车与比亚迪，认为上海拍油车牌不划算且油车将被加速限行淘汰，但缺乏实测数据支撑。",
            "atomic_claims": [
                {"aspect": "政策与牌照", "claim": "认为未来油价上涨且绿牌补贴持续，油车将率先面临限行淘汰", "polarity": "正面"},
                {"aspect": "品牌推荐", "claim": "认为不懂技术可直接无脑买比亚迪全系产品", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "补充盲区/指出缺点",
            "vote_comment_ratio_hint": "低互动冷门",
            "comment_delta": ["评论纠正「绿牌永远免费送」的乐观预期：绿牌保有量超过蓝牌后可能停止免费发放，建议尽早占位"],
            "credibility_adjustment": "提示核查/降权"
        },
        "persona_query_index": {
            "persona_label": "高情绪比亚迪拥趸（上海绿牌唱多派，无实测数据）",
            "searchable_tags": ["情绪宣泄", "品牌拥趸", "上海绿牌", "低干货", "比亚迪粉丝", "明确支持"]
        }
    },
    "Answer_5639967567340686543": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "普通经验分享",
            "interest_bias": "纯情绪宣泄",
            "experience_depth": "明确一手亲历",
            "demographics_and_context": ["电车车主", "交通/公交爱好者"],
            "topic_facets": [
                {"axis": "表达方式", "value": "24条反讽清单回击油电对立"},
                {"axis": "持有身份", "value": "实际电车车主"}
            ],
            "persona_evidence": "简介为「全国知名公交迷、交通迷」，正文开头自述「自从买了电车、上了网、听油车车主说了」，通篇以反讽罗列网络常见黑电车话术。"
        },
        "content_analysis": {
            "stance": "质疑问题前提/转移焦点",
            "conditions": [],
            "evidence_type": ["纯情绪输出", "类比推理/主观判断"],
            "content_authenticity": "常规个人观点",
            "emotion_level": 4,
            "info_density": 2,
            "one_line_summary": "电车车主以24条反讽段子嘲讽网络上脱离日常场景的极端“黑电车”论调，实为反驳“开一年怀念油车”的预设。",
            "atomic_claims": [
                {"aspect": "网络舆论偏差", "claim": "网上对电车的诸多负面指控（如天天零下30度跑1000km高速、电池3年报废、动能回收不能关）严重脱离普通车主日常现实", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "同经历交叉印证",
            "vote_comment_ratio_hint": "高赞认同型",
            "comment_delta": ["有油车车主在评论区补充：感谢电车竞争把原本20万的油车价格打了下来，实际惠及油车买家"],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "用反讽清单回击网络油电骂战的高赞电车车主",
            "searchable_tags": ["电车车主", "反讽吐槽", "高赞段子", "质疑前提", "高情绪", "交通迷"]
        }
    },
    "Article_-2649511794538432698": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "无认证但有硬核实测",
            "interest_bias": "相对中立",
            "experience_depth": "明确一手亲历",
            "demographics_and_context": ["35岁", "10年经验前端/iOS程序员", "原上海税前2万", "河南新乡人", "已婚有幼儿园女儿", "月房贷4000+"],
            "topic_facets": [
                {"axis": "技术栈", "value": "纯前端（Vue 6年 + iOS 4年）"},
                {"axis": "地域迁移", "value": "上海被裁后返乡河南三四线"},
                {"axis": "家庭负债", "value": "有房贷4000+/月+育儿刚性支出"},
                {"axis": "当前状态", "value": "失业半年投数千份简历遇冷"}
            ],
            "persona_evidence": "自述35岁、iOS 4年+Web 6年、原上海写Vue税前2万住宿舍周末回新乡，今年N+1裁员后返乡半年投数千份简历。"
        },
        "content_analysis": {
            "stance": "明确支持/推荐",
            "conditions": ["此处「支持」指确认35岁危机真实存在且在AI与行业收缩下加剧"],
            "evidence_type": ["个人经历/个案叙述", "一手账单/量化数据"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 3,
            "info_density": 5,
            "one_line_summary": "35岁十年纯前端被裁返乡河南后求职半年遇冷，切身感受到不仅是地域薪资断崖，更是纯前端岗位收缩与AI重定价写代码价值。",
            "atomic_claims": [
                {"aspect": "年龄与招聘门槛", "claim": "35岁纯前端在招聘市场面临明显30岁以下门槛，返乡三四线城市后岗位极少且薪资从2万断崖跌至数千", "polarity": "负面"},
                {"aspect": "技能单一风险", "claim": "行业收缩叠加AI编程导致纯前端单一技能岗位锐减，招聘普遍转向全栈或AI应用开发", "polarity": "负面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "正反争议分化",
            "vote_comment_ratio_hint": "高评争议型",
            "comment_delta": ["评论区一方面高度共鸣普通IT人房贷锁死困境，另一方面有网友质疑「文章说回河南了，为何账号IP又显示在上海」，提示需核查时间线或返沪求职情况"],
            "credibility_adjustment": "提示核查/降权"
        },
        "persona_query_index": {
            "persona_label": "背负房贷被裁返乡求职遇冷的35岁十年纯前端程序员",
            "searchable_tags": ["35岁程序员", "纯前端", "被裁员", "一线返乡", "有房贷有娃", "一线亲历者", "评论质疑IP"]
        }
    },
    "Answer_-5242646674445849003": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "无认证但有硬核实测",
            "interest_bias": "相对中立",
            "experience_depth": "长期重度/多轮追更",
            "demographics_and_context": ["38岁被裁程序员", "现为出海APP开发者", "蹲守400人35+互助群半年"],
            "topic_facets": [
                {"axis": "年龄阶段", "value": "38岁大龄程序员"},
                {"axis": "转型方向", "value": "独立/出海APP开发"},
                {"axis": "观察样本", "value": "400人35+程序员互助群半年追踪"}
            ],
            "persona_evidence": "简介为「APP开发者，专注于出海赛道」，正文自述38岁因团队年轻化N+1被裁，蹲守400人互助群半年梳理同行真实去向。"
        },
        "content_analysis": {
            "stance": "中立权衡/视情况",
            "conditions": ["不能停留在与25岁竞争同一CRUD岗位却索要高薪"],
            "evidence_type": ["个人经历/个案叙述", "一手账单/量化数据"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 2,
            "info_density": 5,
            "one_line_summary": "38岁被裁转出海的开发者结合400人互助群观察指出，35岁淘汰的是同质化CRUD岗，可行出路是垂直行业活字典、技术决策管理与海外/出海。",
            "atomic_claims": [
                {"aspect": "危机本质", "claim": "35岁危机核心不是不能干，而是继续写CRUD与25岁抢同岗却要求翻倍薪资，简历通过率低六成", "polarity": "负面"},
                {"aspect": "转型出路", "claim": "大龄程序员留存较好的三条路：垂直行业核心模块活字典（往深走）、靠业务判断交差的技术负责人（往宽走）、海外经历或出海（往外走）", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "补充盲区/指出缺点",
            "vote_comment_ratio_hint": "高赞认同型",
            "comment_delta": ["评论区82年老程序员指出前几条路依然极卷或受限于家庭无法出国，补充了第5条可行路径：凭广度去非IT传统企业做全能信息化与AI提效负责人"],
            "credibility_adjustment": "增强可信"
        },
        "persona_query_index": {
            "persona_label": "38岁被裁转型出海并追踪400人互助群的大龄开发者",
            "searchable_tags": ["38岁程序员", "被裁员", "出海开发者", "大龄出路", "互助群样本", "高干货", "评论补充路径"]
        }
    },
    "Article_6137467260836727171": {
        "author_profile": {
            "role_type": "一线亲历者/真实用户",
            "domain_fit": "无认证但有硬核实测",
            "interest_bias": "维权/避雷吐槽",
            "experience_depth": "长期重度/多轮追更",
            "demographics_and_context": ["40岁", "十余年软件外包/政企GIS开发", "上有老下有小"],
            "topic_facets": [
                {"axis": "年龄阶段", "value": "40岁中年程序员"},
                {"axis": "公司与业务类型", "value": "政企/GIS长期驻场外包"},
                {"axis": "家庭压力", "value": "上有老下有小不敢裸辞"}
            ],
            "persona_evidence": "自述今年四十岁，深耕政企软件/GIS/微服务交付与长期驻场外包十几年，经历过合同不续签与大龄面试碾压。"
        },
        "content_analysis": {
            "stance": "明确反对/劝退",
            "conditions": ["针对长期滞留驻场外包、靠标准框架搬砖的职业路径"],
            "evidence_type": ["个人经历/个案叙述", "底层原理/行业机制"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 3,
            "info_density": 4,
            "one_line_summary": "40岁政企外包老兵坦言中年危机核心是「性价比贬值」，常规微服务框架壁垒已被新人与AI削薄，警告长期驻场外包是温水煮青蛙。",
            "atomic_claims": [
                {"aspect": "中年性价比贬值", "claim": "企业眼中中年程序员薪资高但精力与服从度不如年轻人，常规微服务/中间件经验极易被新人和AI替代", "polarity": "负面"},
                {"aspect": "外包职业陷阱", "claim": "长期驻场外包本质是劳动力租赁，技术碎片化且无核心话语权，最容易在中年被替换", "polarity": "负面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "补充盲区/指出缺点",
            "vote_comment_ratio_hint": "高评争议型",
            "comment_delta": ["评论区追问若外包被裁是否考虑单干，并有网友提出纯软件应用层无护城河，建议转向结合物理世界/二产的CV视觉与算法应用开发"],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "深耕政企GIS十余年、看透外包陷阱的40岁中年程序员",
            "searchable_tags": ["40岁程序员", "外包驻场", "政企软件", "中年危机", "劝退外包", "一线亲历者"]
        }
    },
    "Answer_1246295016118021901": {
        "author_profile": {
            "role_type": "行业从业者/内部人士",
            "domain_fit": "本领域专业认证",
            "interest_bias": "相对中立",
            "experience_depth": "长期重度/多轮追更",
            "demographics_and_context": ["北京万方数据技术研发中心副经理", "研发管理者/带团队"],
            "topic_facets": [
                {"axis": "职级角色", "value": "研发中心副经理（技术管理层）"},
                {"axis": "观察视角", "value": "企业级软件工程端到端交付与风控"}
            ],
            "persona_evidence": "官方认证为「北京万方数据股份有限公司 技术研发中心副经理」，简介为「项目管理 带团队」。"
        },
        "content_analysis": {
            "stance": "中立权衡/视情况",
            "conditions": ["个人小工具可由AI平权，但企业级商用系统的安全/合规/长期维护仍需专业研发团队兜底"],
            "evidence_type": ["底层原理/行业机制", "个人经历/个案叙述"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 1,
            "info_density": 5,
            "one_line_summary": "研发管理层指出AI编程既催生个人定制增量，又拉高研发上限，但仅加速局部编码、难以缩短需求对齐与联调验收的端到端周期，企业级兜底仍离不开专业团队。",
            "atomic_claims": [
                {"aspect": "增量需求 vs 商用边界", "claim": "AI满足了过去被搁置的个人/小体量定制需求，但商用系统的安全、合规、责任与长期维护仍需专业研发兜底", "polarity": "中性/条件"},
                {"aspect": "工程效率瓶颈", "claim": "软件工程最复杂的是需求对齐、方案设计、排错联调与质量验收，编码加速未必显著缩短端到端交付周期", "polarity": "中性/条件"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "质疑打脸/明显反驳",
            "vote_comment_ratio_hint": "常规互动",
            "comment_delta": ["评论长文反驳「AI平权」：开发门槛降低只会导致软件严重通胀，而用户注意力有限，最终真正稀缺的推广渠道和平台流量仍被寡头垄断，AI反而加剧马太效应"],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "从企业级工程交付视角理性拆解AI编程的研发管理层",
            "searchable_tags": ["研发管理者", "本领域专业认证", "企业级软件", "AI编程", "理性中立", "评论深度反驳"]
        }
    },
    "Answer_-3633543098071525289": {
        "author_profile": {
            "role_type": "行业从业者/内部人士",
            "domain_fit": "普通经验分享",
            "interest_bias": "纯情绪宣泄",
            "experience_depth": "明确一手亲历",
            "demographics_and_context": ["熟悉AI办公工具推广", "企业一线观察者"],
            "topic_facets": [
                {"axis": "观察对象", "value": "非技术岗位（文员/会计/行政）对AI的态度"},
                {"axis": "观点归因", "value": "归因于部分员工抗拒学习新工具"}
            ],
            "persona_evidence": "未认证无简介，正文自述手把手教文员/行政等岗位安装并演示AI工具仍遭抗拒，语气带明显对「双非大专生」群体的情绪化吐槽。"
        },
        "content_analysis": {
            "stance": "有条件反对/慎选",
            "conditions": ["此处针对「10年内淘汰程序员」：认为大量普通人连极简AI工具都抗拒使用，技术落地阻力大"],
            "evidence_type": ["个人经历/个案叙述", "纯情绪输出"],
            "content_authenticity": "常规个人观点",
            "emotion_level": 4,
            "info_density": 2,
            "one_line_summary": "答主吐槽尽管AI工具学习门槛极低，许多传统办公岗员工仍抗拒使用，借此反衬技术普及远没想象中快。",
            "atomic_claims": [
                {"aspect": "AI普及阻力", "claim": "即便AI将脚本自动化门槛降到自然语言对话级别，大量重复性办公岗位从业者依然抗拒上手", "polarity": "中性/条件"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "质疑打脸/明显反驳",
            "vote_comment_ratio_hint": "高评争议型",
            "comment_delta": ["高赞评论一针见血反杀：并非员工学不会，而是激励错配——员工用AI提效后不会涨薪，反而会触发公司裁员并让留下的人承担更多工作量"],
            "credibility_adjustment": "提示核查/降权"
        },
        "persona_query_index": {
            "persona_label": "吐槽职场人抗拒AI但被评论区点破「激励错配」的观察者",
            "searchable_tags": ["情绪吐槽", "AI普及阻力", "职场激励", "评论反杀", "提示核查"]
        }
    },
    "Answer_-4158512540975340607": {
        "author_profile": {
            "role_type": "专业人士/学术研究者",
            "domain_fit": "本领域专业认证",
            "interest_bias": "相对中立",
            "experience_depth": "长期重度/多轮追更",
            "demographics_and_context": ["近十年经验高校教师/辅导员", "全球职业生涯规划师(GCDF)", "法律职业资格证持证人"],
            "topic_facets": [
                {"axis": "指导视角", "value": "高校辅导员+职业规划师（见过大量学生案例）"},
                {"axis": "决策框架", "value": "按专业学历门槛与个人诉求分层"}
            ],
            "persona_evidence": "简介写明近十年高校教师、高校辅导员证及GCDF职业规划师证，官方认证法律职业资格证，结合带过的不同毕业生案例作答。"
        },
        "content_analysis": {
            "stance": "中立权衡/视情况",
            "conditions": ["医院/体制内/高学历门槛专业或想换平台城市者适合考研", "开发/设计/运营等重实践岗位且有好offer者适合直接工作"],
            "evidence_type": ["个人经历/个案叙述", "底层原理/行业机制"],
            "content_authenticity": "高原创亲历",
            "emotion_level": 1,
            "info_density": 4,
            "one_line_summary": "十年高校辅导员兼职业规划师指出，考研仅适合有明确学历门槛或换平台诉求者，切忌为逃避就业跟风备考；重实践岗位可先工作攒经验。",
            "atomic_claims": [
                {"aspect": "考研适用与陷阱", "claim": "有明确硕士门槛（医院/体制内）或换平台诉求适合考研；逃避面试跟风考研极易落榜并错失秋招黄金期", "polarity": "中性/条件"},
                {"aspect": "直接工作优势", "claim": "开发、设计、运营等重实践岗位早入行攒项目经验成长快，后续若缺学历可用非全补足", "polarity": "正面"}
            ]
        },
        "comment_crosscheck": {
            "comment_signal": "常规互动/无实质增量",
            "vote_comment_ratio_hint": "低互动冷门",
            "comment_delta": [],
            "credibility_adjustment": "保持中性"
        },
        "persona_query_index": {
            "persona_label": "拥有十年毕业生案例经验的高校辅导员兼职业规划师",
            "searchable_tags": ["高校辅导员", "职业规划师", "本领域专业认证", "考研vs工作", "理性中立", "高干货"]
        }
    }
}

# 4个领域各抽1条作为固定评测集，其余8条作为首批黄金 SFT 训练集
EVAL_IDS = {
    "Answer_8140513358128798300",   # 消费决策（多年追更+评论印证）
    "Article_-2649511794538432698", # 职场规划（35岁前端+评论质疑IP）
    "Answer_1246295016118021901",   # 科技AI（研发副经理+评论深度反驳）
    "Answer_-4158512540975340607",  # 学业就业（高校辅导员）
}


def validate_annotation(ann: dict, schema: dict, sample_id: str):
    for key in schema["required"]:
        assert key in ann, f"{sample_id}: missing top key {key}"
    # Validate enum constraints
    ap_props = schema["properties"]["author_profile"]["properties"]
    for field in ["role_type", "domain_fit", "interest_bias", "experience_depth"]:
        val = ann["author_profile"][field]
        allowed = ap_props[field]["enum"]
        assert val in allowed, f"{sample_id}: author_profile.{field}={val!r} not in {allowed}"

    ca_props = schema["properties"]["content_analysis"]["properties"]
    for field in ["stance", "content_authenticity"]:
        val = ann["content_analysis"][field]
        allowed = ca_props[field]["enum"]
        assert val in allowed, f"{sample_id}: content_analysis.{field}={val!r} not in {allowed}"
    for ev in ann["content_analysis"]["evidence_type"]:
        allowed = ca_props["evidence_type"]["items"]["enum"]
        assert ev in allowed, f"{sample_id}: evidence_type={ev!r} not in {allowed}"
    assert 1 <= ann["content_analysis"]["emotion_level"] <= 5
    assert 1 <= ann["content_analysis"]["info_density"] <= 5

    cc_props = schema["properties"]["comment_crosscheck"]["properties"]
    for field in ["comment_signal", "vote_comment_ratio_hint", "credibility_adjustment"]:
        val = ann["comment_crosscheck"][field]
        allowed = cc_props[field]["enum"]
        assert val in allowed, f"{sample_id}: comment_crosscheck.{field}={val!r} not in {allowed}"


def main():
    schema = json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))
    raw_map = {}
    with Path("data/raw_samples.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            raw_map[rec["sample_id"]] = rec

    annotated_rows = []
    train_chatml = []
    eval_chatml = []

    for sid, ann in GOLD_ANNOTATIONS.items():
        assert sid in raw_map, f"Missing raw sample {sid}"
        validate_annotation(ann, schema, sid)
        rec = raw_map[sid]
        annotated_rows.append({"raw": rec, "tags": ann})

        chatml_item = {
            "sample_id": sid,
            "domain": rec["domain"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_input(rec)},
                {"role": "assistant", "content": json.dumps(ann, ensure_ascii=False)},
            ],
        }
        if sid in EVAL_IDS:
            eval_chatml.append(chatml_item)
        else:
            train_chatml.append(chatml_item)

    Path("data/gold_annotated.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in annotated_rows) + "\n",
        encoding="utf-8",
    )
    Path("data/gold_sft_chatml.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_chatml) + "\n",
        encoding="utf-8",
    )
    Path("data/eval_set_chatml.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_chatml) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] Validated {len(annotated_rows)} gold annotations -> "
        f"gold_annotated.jsonl ({len(annotated_rows)}), "
        f"gold_sft_chatml.jsonl ({len(train_chatml)}), "
        f"eval_set_chatml.jsonl ({len(eval_chatml)})"
    )


if __name__ == "__main__":
    main()
