"""Real-flight data preparation: from raw flight log and video to a frame table.

The stages run in order: ``flight_log`` recovers the operational flight from
the telemetry log; ``clips`` inventories the camera clips on one video clock;
``sync`` anchors that clock to flight time; ``extract`` and ``naming`` produce
one frame per flight second; ``join`` attaches telemetry and ``quality``
measures; and ``sampling`` thins correlated frames and assigns segments and
geographic splits. ``cloud_cache`` supports streaming the footage from cloud
storage on macOS.
"""
