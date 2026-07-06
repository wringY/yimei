// 清空现有数据（仅用于 Mock 初始化）
MATCH (n) DETACH DELETE n;

// 创建项目节点
CREATE (:Project {name: "玻尿酸", category: "注射", price_min: 3000, price_max: 8000, recovery_days: 1});
CREATE (:Project {name: "肉毒素", category: "注射", price_min: 1500, price_max: 5000, recovery_days: 1});
CREATE (:Project {name: "热玛吉", category: "仪器", price_min: 15000, price_max: 30000, recovery_days: 3});
CREATE (:Project {name: "超声刀", category: "仪器", price_min: 8000, price_max: 20000, recovery_days: 3});
CREATE (:Project {name: "光子嫩肤", category: "光电", price_min: 1500, price_max: 3000, recovery_days: 1});
CREATE (:Project {name: "瘦脸针", category: "注射", price_min: 2000, price_max: 5000, recovery_days: 1});
CREATE (:Project {name: "双眼皮手术", category: "手术", price_min: 5000, price_max: 15000, recovery_days: 14});
CREATE (:Project {name: "鼻综合", category: "手术", price_min: 15000, price_max: 50000, recovery_days: 30});
CREATE (:Project {name: "水光针", category: "注射", price_min: 1500, price_max: 4000, recovery_days: 1});
CREATE (:Project {name: "自体脂肪填充", category: "手术", price_min: 15000, price_max: 30000, recovery_days: 14});

// 创建效果节点
CREATE (:Effect {name: "改善面部凹陷", severity: "none"});
CREATE (:Effect {name: "去除皱纹", severity: "none"});
CREATE (:Effect {name: "皮肤紧致提升", severity: "none"});
CREATE (:Effect {name: "美白提亮", severity: "none"});
CREATE (:Effect {name: "改善轮廓", severity: "none"});

// 创建禁忌症节点
CREATE (:Condition {name: "孕妇"});
CREATE (:Condition {name: "哺乳期"});
CREATE (:Condition {name: "金属植入物"});
CREATE (:Condition {name: "重症肌无力"});
CREATE (:Condition {name: "严重皮肤病"});

// 创建用户画像节点
CREATE (:UserProfile {age_range: "25-35", skin_type: "油皮"});
CREATE (:UserProfile {age_range: "35-50", skin_type: "干皮"});
CREATE (:UserProfile {age_range: "20-30", skin_type: "混合皮"});

// 关系：项目→效果
MATCH (p:Project {name: "玻尿酸"}), (e:Effect {name: "改善面部凹陷"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "肉毒素"}), (e:Effect {name: "去除皱纹"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "热玛吉"}), (e:Effect {name: "皮肤紧致提升"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "超声刀"}), (e:Effect {name: "皮肤紧致提升"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "光子嫩肤"}), (e:Effect {name: "美白提亮"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "瘦脸针"}), (e:Effect {name: "改善轮廓"}) CREATE (p)-[:HAS_EFFECT]->(e);

// 关系：项目→禁忌症
MATCH (p:Project {name: "肉毒素"}), (c:Condition {name: "孕妇"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "肉毒素"}), (c:Condition {name: "重症肌无力"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "超声刀"}), (c:Condition {name: "金属植入物"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "光子嫩肤"}), (c:Condition {name: "严重皮肤病"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);

// 关系：替代方案
MATCH (p1:Project {name: "玻尿酸"}), (p2:Project {name: "自体脂肪填充"}) CREATE (p1)-[:ALTERNATIVE_TO]->(p2);
MATCH (p1:Project {name: "热玛吉"}), (p2:Project {name: "超声刀"}) CREATE (p1)-[:ALTERNATIVE_TO]->(p2);

// 关系：适合人群
MATCH (p:Project {name: "水光针"}), (u:UserProfile {age_range: "25-35"}) CREATE (p)-[:SUITABLE_FOR]->(u);
MATCH (p:Project {name: "热玛吉"}), (u:UserProfile {age_range: "35-50"}) CREATE (p)-[:SUITABLE_FOR]->(u);
MATCH (p:Project {name: "光子嫩肤"}), (u:UserProfile {age_range: "20-30"}) CREATE (p)-[:SUITABLE_FOR]->(u);
