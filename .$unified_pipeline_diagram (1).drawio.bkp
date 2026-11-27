<mxfile host="app.diagrams.net" modified="2026-11-03T00:00:00.000Z" agent="Gemini" version="21.0.0" type="device">
  <diagram id="unified-pipeline-diagram" name="Unified Autonomous Drone Pipeline">
    <mxGraphModel dx="1200" dy="2000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="850" pageHeight="2200" math="1" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />

        <!-- START -->
        <mxCell id="start" value="START" style="ellipse;whiteSpace=wrap;html=1;fillColor=#E1F5FE;strokeColor=#0288D1;fontColor=#01579B;fontStyle=1;fontSize=14;" vertex="1" parent="1">
          <mxGeometry x="365" y="40" width="120" height="50" as="geometry" />
        </mxCell>

        <!-- MODULE C -->
        <mxCell id="mod_c" value="&lt;b&gt;MODULE C&lt;/b&gt;&lt;br&gt;Automated Drone Controller&lt;br&gt;• Plan pathway (grid/pixel)&lt;br&gt;• Execute flight &amp; capture video" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#EDE7F6;strokeColor=#7E57C2;fontColor=#4A148C;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="310" y="120" width="230" height="80" as="geometry" />
        </mxCell>

        <!-- MODULE A START -->
        <mxCell id="mod_a_rcv" value="&lt;b&gt;MODULE A&lt;/b&gt;&lt;br&gt;Receive image from Module C" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="240" width="220" height="50" as="geometry" />
        </mxCell>

        <mxCell id="mod_a_prep" value="Check &amp; prepare image" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="325" y="315" width="200" height="45" as="geometry" />
        </mxCell>

        <mxCell id="mod_a_detect" value="AI detects solar panels" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="325" y="380" width="200" height="45" as="geometry" />
        </mxCell>

        <!-- DECISION: Panel Detected? -->
        <mxCell id="dec_panel" value="Panel&lt;br&gt;detected?" style="rhombus;whiteSpace=wrap;html=1;fillColor=#FFF3E0;strokeColor=#F57C00;fontColor=#E65100;fontStyle=1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="355" y="450" width="140" height="70" as="geometry" />
        </mxCell>

        <mxCell id="rec_status" value="Record image and&lt;br&gt;detection status" style="shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;fixedSize=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=11;" vertex="1" parent="1">
          <mxGeometry x="130" y="462.5" width="180" height="45" as="geometry" />
        </mxCell>

        <mxCell id="locate_panel" value="Locate panel using bounding box" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="325" y="550" width="200" height="45" as="geometry" />
        </mxCell>

        <mxCell id="analyse_panel" value="Analyse panel condition" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="325" y="615" width="200" height="45" as="geometry" />
        </mxCell>

        <!-- DECISION: Visible Condition? -->
        <mxCell id="dec_vis" value="Visible&lt;br&gt;condition?" style="rhombus;whiteSpace=wrap;html=1;fillColor=#FFF3E0;strokeColor=#F57C00;fontColor=#E65100;fontStyle=1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="355" y="685" width="140" height="70" as="geometry" />
        </mxCell>

        <mxCell id="cond_normal" value="Normal" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="220" y="780" width="100" height="40" as="geometry" />
        </mxCell>

        <mxCell id="cond_dirty" value="Dirty or soiled" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="375" y="780" width="100" height="40" as="geometry" />
        </mxCell>

        <mxCell id="cond_damaged" value="Damaged" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="530" y="780" width="100" height="40" as="geometry" />
        </mxCell>

        <mxCell id="save_results" value="Save detection results" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="325" y="850" width="200" height="45" as="geometry" />
        </mxCell>

        <mxCell id="export_data" value="Export panel ID candidate, class,&lt;br&gt;confidence, pixel coordinates" style="shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;fixedSize=1;fillColor=#E8F5E9;strokeColor=#66BB6A;fontColor=#1B5E20;fontSize=11;" vertex="1" parent="1">
          <mxGeometry x="300" y="915" width="250" height="50" as="geometry" />
        </mxCell>

        <!-- MODULE B -->
        <mxCell id="mod_b_track" value="&lt;b&gt;MODULE B&lt;/b&gt;&lt;br&gt;Tracking (&quot;Panel #1, Panel #2...&quot;)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E3F2FD;strokeColor=#42A5F5;fontColor=#0D47A1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="995" width="220" height="50" as="geometry" />
        </mxCell>

        <mxCell id="mod_b_pixel" value="&quot;Panel #1 is at THIS pixel in photo&quot;" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E3F2FD;strokeColor=#42A5F5;fontColor=#0D47A1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="1065" width="220" height="45" as="geometry" />
        </mxCell>

        <mxCell id="mod_b_gps" value="&quot;This pixel = THIS spot on Earth&quot;&lt;br&gt;(Pixel $\rightarrow$ GPS)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E3F2FD;strokeColor=#42A5F5;fontColor=#0D47A1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="1130" width="220" height="50" as="geometry" />
        </mxCell>

        <mxCell id="mod_b_map" value="Pin it on the map!&lt;br&gt;(GeoJSON $\rightarrow$ Folium Map)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E3F2FD;strokeColor=#42A5F5;fontColor=#0D47A1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="1200" width="220" height="50" as="geometry" />
        </mxCell>

        <!-- MODULE D -->
        <mxCell id="mod_d_integrate" value="&lt;b&gt;MODULE D&lt;/b&gt;&lt;br&gt;Integrate Mission Data&lt;br&gt;• Flight Status, Battery, GPS (Module C)&lt;br&gt;• Targets &amp; Defects (Module A)&lt;br&gt;• Geolocation Mapping (Module B)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFDE7;strokeColor=#FBC02D;fontColor=#F57F17;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="290" y="1285" width="270" height="90" as="geometry" />
        </mxCell>

        <mxCell id="mod_d_analyze" value="Analyze Mission Status&lt;br&gt;• Coverage Monitoring&lt;br&gt;• Progress Tracking&lt;br&gt;• Equipment Status" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFDE7;strokeColor=#FBC02D;fontColor=#F57F17;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="305" y="1400" width="240" height="70" as="geometry" />
        </mxCell>

        <!-- DECISION: Alert Needed? -->
        <mxCell id="dec_alert" value="Alert&lt;br&gt;Needed?" style="rhombus;whiteSpace=wrap;html=1;fillColor=#FFF3E0;strokeColor=#F57C00;fontColor=#E65100;fontStyle=1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="355" y="1495" width="140" height="70" as="geometry" />
        </mxCell>

        <mxCell id="gen_alert" value="Generate Alert&lt;br&gt;Notification" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFEBEE;strokeColor=#EF5350;fontColor=#C62828;fontStyle=1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="140" y="1507.5" width="160" height="45" as="geometry" />
        </mxCell>

        <mxCell id="dashboard" value="Mission Dashboard&lt;br&gt;• Live Map &amp; Drone Position&lt;br&gt;• Target Locations &amp; Mission Stats&lt;br&gt;• System Alerts" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFDE7;strokeColor=#FBC02D;fontColor=#F57F17;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="300" y="1595" width="250" height="80" as="geometry" />
        </mxCell>

        <mxCell id="display" value="Display Real-Time Monitoring" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#4CAF50;fontColor=#1B5E20;fontStyle=1;fontSize=12;" vertex="1" parent="1">
          <mxGeometry x="315" y="1700" width="220" height="50" as="geometry" />
        </mxCell>

        <!-- END -->
        <mxCell id="end" value="END" style="ellipse;whiteSpace=wrap;html=1;fillColor=#E1F5FE;strokeColor=#0288D1;fontColor=#01579B;fontStyle=1;fontSize=14;" vertex="1" parent="1">
          <mxGeometry x="365" y="1775" width="120" height="50" as="geometry" />
        </mxCell>

        <!-- EDGES / CONNECTIONS -->
        <!-- Start -> Mod C -->
        <mxCell id="e1" edge="1" parent="1" source="start" target="mod_c" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Mod C -> Mod A -->
        <mxCell id="e2" value="Image / Video Frames" edge="1" parent="1" source="mod_c" target="mod_a_rcv" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#2E7D32;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Mod C Telemetry -> Mod D Integrate -->
        <mxCell id="e_telemetry" value="Telemetry Stream (Flight Status, Battery, GPS Position)" edge="1" parent="1" source="mod_c" target="mod_d_integrate" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;entryX=0;entryY=0.5;entryDx=0;entryDy=0;fontColor=#6A1B9A;fontStyle=1;">
          <mxGeometry relative="1" as="geometry">
            <Array as="points">
              <mxPoint x="80" y="160" />
              <mxPoint x="80" y="1330" />
            </Array>
          </mxGeometry>
        </mxCell>

        <!-- Mod A internal connections -->
        <mxCell id="e3" edge="1" parent="1" source="mod_a_rcv" target="mod_a_prep" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e4" edge="1" parent="1" source="mod_a_prep" target="mod_a_detect" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e5" edge="1" parent="1" source="mod_a_detect" target="dec_panel" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Decision Panel: NO -->
        <mxCell id="e6" value="NO" edge="1" parent="1" source="dec_panel" target="rec_status" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#C62828;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Decision Panel: YES -->
        <mxCell id="e7" value="YES" edge="1" parent="1" source="dec_panel" target="locate_panel" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#2E7D32;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Rec Status -> Save Results -->
        <mxCell id="e8" edge="1" parent="1" source="rec_status" target="save_results" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;entryX=0;entryY=0.5;entryDx=0;entryDy=0;">
          <mxGeometry relative="1" as="geometry">
            <Array as="points">
              <mxPoint x="220" y="872.5" />
            </Array>
          </mxGeometry>
        </mxCell>

        <mxCell id="e9" edge="1" parent="1" source="locate_panel" target="analyse_panel" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e10" edge="1" parent="1" source="analyse_panel" target="dec_vis" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Visible condition branches -->
        <mxCell id="e11" value="Normal" edge="1" parent="1" source="dec_vis" target="cond_normal" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#2E7D32;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e12" value="Dirty / Soiled" edge="1" parent="1" source="dec_vis" target="cond_dirty" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#F57F17;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e13" value="Damaged" edge="1" parent="1" source="dec_vis" target="cond_damaged" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#C62828;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Conditions -> Save Results -->
        <mxCell id="e14" edge="1" parent="1" source="cond_normal" target="save_results" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e15" edge="1" parent="1" source="cond_dirty" target="save_results" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e16" edge="1" parent="1" source="cond_damaged" target="save_results" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Save -> Export -->
        <mxCell id="e17" edge="1" parent="1" source="save_results" target="export_data" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Export (Mod A) -> Mod B Tracking -->
        <mxCell id="e18" value="Sends Results to Module B" edge="1" parent="1" source="export_data" target="mod_b_track" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#0D47A1;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Mod B internal -->
        <mxCell id="e19" edge="1" parent="1" source="mod_b_track" target="mod_b_pixel" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e20" edge="1" parent="1" source="mod_b_pixel" target="mod_b_gps" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e21" edge="1" parent="1" source="mod_b_gps" target="mod_b_map" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Mod B -> Mod D Integrate -->
        <mxCell id="e22" edge="1" parent="1" source="mod_b_map" target="mod_d_integrate" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Mod D internal -->
        <mxCell id="e23" edge="1" parent="1" source="mod_d_integrate" target="mod_d_analyze" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <mxCell id="e24" edge="1" parent="1" source="mod_d_analyze" target="dec_alert" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Decision Alert: YES -->
        <mxCell id="e25" value="YES" edge="1" parent="1" source="dec_alert" target="gen_alert" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#C62828;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Decision Alert: NO -->
        <mxCell id="e26" value="NO" edge="1" parent="1" source="dec_alert" target="dashboard" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;fontColor=#2E7D32;fontStyle=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Gen Alert -> Dashboard -->
        <mxCell id="e27" edge="1" parent="1" source="gen_alert" target="dashboard" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;entryX=0;entryY=0.5;entryDx=0;entryDy=0;">
          <mxGeometry relative="1" as="geometry">
            <Array as="points">
              <mxPoint x="220" y="1635" />
            </Array>
          </mxGeometry>
        </mxCell>

        <!-- Dashboard -> Display -->
        <mxCell id="e28" edge="1" parent="1" source="dashboard" target="display" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

        <!-- Display -> End -->
        <mxCell id="e29" edge="1" parent="1" source="display" target="end" style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;">
          <mxGeometry relative="1" as="geometry" />
        </mxCell>

      </root>
    </mxGraphModel>
  </diagram>
</mxfile>