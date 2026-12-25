# InfluxDB outage test

**The gateway sent 3038 packets and InfluxDB stored 3038 readings.** The counts matched after a 30-second outage. The test showed no net loss in this run. Counts alone cannot rule out a duplicate offsetting a missing packet.

## Test setup

On 25 December 2026, I started all five services from revision `d4b7332` with the updated Compose configuration. I used a separate Compose project with fresh volumes, prefixed container names and alternate loopback ports because another HVAC stack was already running. Grafana used host port 13000 for this test. The repository configuration uses 3000.

After a 20-second startup delay, the gateway ran 3,000 cycles at 0.1-second intervals for units 101–103. Only unit 101 had the simulated blocked filter. The gateway reports the first reading, alerts and significant changes, so the 9,000 sensor readings produced fewer MQTT packets.

## What happened

| Time (UTC) | Observation |
| --- | --- |
| 08:23:19 | All five containers were running. |
| 08:24:19 | InfluxDB held 373 readings. I stopped only the database. |
| 08:24:20 | The stop completed. The broker, gateway and consumer continued running. |
| 08:24:30 | The consumer reached its 120-record memory limit and began writing overflow to disk. |
| 08:24:50 | I restarted InfluxDB after 30 seconds offline. |
| 08:24:57 | Writes resumed. The consumer flushed 120 records from memory, then replayed 271 from disk. |

The consumer kept retrying while InfluxDB was unavailable. Its overflow file was `/data/hvac_spillover.jsonl` on the `spillover_data` volume. The backlog included records received during retry delays. After replay, the directory was empty. A separate query found 292 stored readings from 08:24:21 inclusive to 08:24:50 exclusive, entirely within the outage.

## Verify the result

Use fresh volumes or record the starting count before the run. About a minute after starting Compose, stop `hvac_influxdb_tsdb`, wait 30 seconds and start it again. After the gateway finishes and the consumer flushes its last batch, compare these values.

| Source | Result |
| --- | ---: |
| Gateway log, packets sent out of 9,000 readings | 3038 |
| InfluxQL `SELECT COUNT(T_ret) FROM fcu_telemetry` in `hvac_pdm` | 3038 |

## Grafana dashboard

Add an InfluxDB data source in Grafana using InfluxQL, URL `http://influxdb:8086` and database `hvac_pdm`. Save and test the connection. Import [hvac.json](../docker/grafana/hvac.json) and select that source. The dashboard shows the last ten minutes by default. Select the test window below for historical data or restart the gateway for another run.

![Grafana showing return and supply temperatures and five-second alert intervals for three fan coil units](hvac.png)

Unit 101 reported persistent alerts. The three early temperature spikes came from simulated events at cycles 60, 140 and 220. A blank alert interval means the unit sent no packet during those five seconds.

Smart HVAC Predictive Maintenance - Internet of Things and Big Data, KBTU  
Team: Mengist Biresaw Nathnael, Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov
